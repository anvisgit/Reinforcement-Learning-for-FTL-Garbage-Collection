#include "nand.h"
#include "ftl.h"
#include "ipc_bridge.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <errno.h>

#if defined(_WIN32)
#include <direct.h>
#define mkdir(path) _mkdir(path)
#else
#include <sys/stat.h>
#define mkdir(path) mkdir(path, 0755)
#endif

/* ─── workload generator ────────────────────────── */
typedef enum { WL_SEQ, WL_RANDOM, WL_HOTCOLD, WL_SHIFTING_HOT } WorkloadType;
#define HOT_BAND_COUNT 5
#define HOT_PHASE_WRITES 5000

static uint64_t next_random(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static void gen_lba(WorkloadType wl, uint32_t step, uint64_t *rng_state,
                    uint32_t *lba_out, uint8_t *buf_out) {
    uint32_t lba;
    if (wl == WL_SEQ) {
        lba = step % LBA_COUNT;
    } else if (wl == WL_RANDOM) {
        lba = (uint32_t)(next_random(rng_state) % LBA_COUNT);
    } else if (wl == WL_HOTCOLD) { /* fixed hot-cold: 20% gets 80% of writes */
        if ((next_random(rng_state) % 100) < 80)
            lba = (uint32_t)(next_random(rng_state) % (LBA_COUNT / 5));
        else
            lba = LBA_COUNT / 5 + (uint32_t)(next_random(rng_state) % (LBA_COUNT * 4 / 5));
    } else { /* shift the hot band every 5,000 host writes */
        const uint32_t band_size = LBA_COUNT / HOT_BAND_COUNT;
        const uint32_t hot_start = ((step / HOT_PHASE_WRITES) % HOT_BAND_COUNT) * band_size;
        if ((next_random(rng_state) % 100) < 80) {
            lba = hot_start + (uint32_t)(next_random(rng_state) % band_size);
        } else {
            uint32_t cold_slot = (uint32_t)(next_random(rng_state) % (LBA_COUNT - band_size));
            lba = cold_slot < hot_start ? cold_slot : cold_slot + band_size;
        }
    }
    *lba_out = lba;
    /* fill page data with identifiable pattern */
    for (int i = 0; i < (int)PAGE_SIZE; i++)
        buf_out[i] = (uint8_t)((lba + i + step) & 0xFF);
}

/* ─── WAF record at intervals ───────────────────── */
#define RECORD_INTERVAL 1000
#define MAX_RECORDS     200

typedef struct {
    uint64_t host_writes;
    double   waf;
    uint64_t gc_runs;
    double   erase_sd;
    uint32_t erase_min;
    uint32_t erase_max;
} Record;

/* ─── RL victim picker via IPC ──────────────────── */

static uint32_t rl_pick_via_ipc(void *ctx, uint32_t *cand, uint32_t n_cand,
                                  float *features) {
    FTL *ftl = *(FTL **)ctx;

    /* reward for the previous GC decision is negative copy cost, optionally
       adjusted by the change in erase-count spread. On the
       very first call there is no previous decision, so reward = 0. */
    double reward = ftl->last_gc_reward;

    /* exact feature count: 4 global + 5 per candidate (see ftl_state_vector) */
    uint32_t n_feat = 4 + n_cand * 5;
    if (n_feat > IPC_MAX_FEAT) n_feat = IPC_MAX_FEAT;

    return ipc_call_agent(features, n_feat < 4 ? 4 : n_feat,
                          cand, n_cand, reward);
}

/* ─── run one benchmark ─────────────────────────── */
typedef struct {
    Record   records[MAX_RECORDS];
    uint32_t n_records;
    double   final_waf;
    uint64_t total_gc_runs;
    uint64_t total_gc_copies;
    uint64_t seed;
    double   erase_sd;
    uint32_t erase_min;
    uint32_t erase_max;
    char     name[32];
} BenchResult;

static void erase_stats(NANDDevice *nand, double *sd,
                        uint32_t *min_pe, uint32_t *max_pe) {
    double mean = 0.0, sum_sq = 0.0;
    *min_pe = UINT32_MAX;
    *max_pe = 0;
    for (uint32_t b = 0; b < NUM_BLOCKS; b++) {
        uint32_t pe = nand->blocks[b].pe_count;
        mean += pe;
        if (pe < *min_pe) *min_pe = pe;
        if (pe > *max_pe) *max_pe = pe;
    }
    mean /= NUM_BLOCKS;
    for (uint32_t b = 0; b < NUM_BLOCKS; b++) {
        double d = (double)nand->blocks[b].pe_count - mean;
        sum_sq += d * d;
    }
    *sd = sqrt(sum_sq / NUM_BLOCKS);
}

static BenchResult run_bench(GCPolicy policy, WorkloadType wl,
                                  uint32_t n_writes, const char *name, uint64_t seed,
                              bool use_ipc) {
    BenchResult res = {0};
    strncpy(res.name, name, 31);
    res.seed = seed;

    NANDDevice *nand = nand_create();
    FTL        *ftl  = ftl_create(nand, policy, seed ^ UINT64_C(0xd1b54a32d192ed03));
    uint64_t workload_rng = seed ? seed : 1;

    FTL *ftl_ptr = ftl;
    const char *wear_env = getenv("FTL_WEAR_LAMBDA");
    ftl->wear_lambda = wear_env ? strtod(wear_env, NULL) : 0.0;
    if (use_ipc) {
        ftl->gc_policy      = GC_POLICY_RL;
        ftl->rl_ctx         = &ftl_ptr;
        ftl->rl_pick_victim = rl_pick_via_ipc;
    }

    uint8_t buf[PAGE_SIZE];
    uint64_t max_gc_runs = use_ipc ? (uint64_t)n_writes * 4 : UINT64_MAX;

    for (uint32_t i = 0; i < n_writes; i++) {
        uint32_t lba;
        gen_lba(wl, i, &workload_rng, &lba, buf);
        ftl_write(ftl, lba, buf);

        if (use_ipc && ftl->total_gc_runs > max_gc_runs) {
            fprintf(stderr, "  [safety] GC run cap hit, ending episode early at write %u\n", i);
            break;
        }

        if (i % RECORD_INTERVAL == 0 && res.n_records < MAX_RECORDS) {
            Record *record = &res.records[res.n_records];
            record->host_writes = nand->host_writes;
            record->waf = ftl_waf(ftl);
            record->gc_runs = ftl->total_gc_runs;
            erase_stats(nand, &record->erase_sd, &record->erase_min, &record->erase_max);
            res.n_records++;
        }
    }

    res.final_waf     = ftl_waf(ftl);
    res.total_gc_runs  = ftl->total_gc_runs;
    res.total_gc_copies= ftl->total_gc_copies;
    erase_stats(nand, &res.erase_sd, &res.erase_min, &res.erase_max);

    if (use_ipc) {
        /* signal done */
        ipc_send_done(ftl->last_gc_reward);
    }

    ftl_print_stats(ftl);
    ftl_destroy(ftl);
    nand_destroy(nand);
    return res;
}

/* ─── save results to CSV ───────────────────────── */
static void save_csv(BenchResult *results, int n, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) { perror("fopen"); return; }
    fprintf(f, "policy,seed,host_writes,waf,gc_runs,erase_sd,erase_min,erase_max\n");
    for (int r = 0; r < n; r++) {
        for (uint32_t i = 0; i < results[r].n_records; i++) {
            fprintf(f, "%s,%lu,%lu,%.6f,%lu,%.6f,%u,%u\n",
                results[r].name,
                (unsigned long)results[r].seed,
                (unsigned long)results[r].records[i].host_writes,
                results[r].records[i].waf,
                (unsigned long)results[r].records[i].gc_runs,
                results[r].records[i].erase_sd,
                results[r].records[i].erase_min,
                results[r].records[i].erase_max);
        }
    }
    fclose(f);
    printf("Saved: %s\n", path);
}

static void save_summary(BenchResult *results, int n, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "policy,seed,final_waf,total_gc_runs,total_gc_copies,erase_sd,erase_min,erase_max\n");
    for (int r = 0; r < n; r++) {
        fprintf(f, "%s,%lu,%.6f,%lu,%lu,%.6f,%u,%u\n",
            results[r].name,
            (unsigned long)results[r].seed,
            results[r].final_waf,
            (unsigned long)results[r].total_gc_runs,
            (unsigned long)results[r].total_gc_copies,
            results[r].erase_sd,
            results[r].erase_min,
            results[r].erase_max);
    }
    const char *policies[] = {"greedy", "random", "cost_benefit", "ppo"};
    for (size_t p = 0; p < sizeof(policies) / sizeof(policies[0]); p++) {
        double sum = 0.0, sum_sq = 0.0;
        uint64_t count = 0;
        for (int r = 0; r < n; r++) if (strcmp(results[r].name, policies[p]) == 0) {
            sum += results[r].final_waf;
            sum_sq += results[r].final_waf * results[r].final_waf;
            count++;
        }
        if (count > 1) {
            double mean = sum / count;
            double variance = (sum_sq - sum * mean) / (count - 1);
            fprintf(f, "%s_mean,all,%.6f,0,0,0,0,0\n", policies[p], mean);
            fprintf(f, "%s_stddev,all,%.6f,0,0,0,0,0\n", policies[p], sqrt(variance > 0.0 ? variance : 0.0));
        }
    }
    fclose(f);
    printf("Saved: %s\n", path);
}

/* ─── main ──────────────────────────────────────── */
int main(int argc, char **argv) {
    bool use_rl  = (argc > 1 && strcmp(argv[1], "--rl") == 0);
    uint64_t base_seed = 1;
    uint32_t n_seeds = use_rl ? 1 : 5;
    const char *workload_name = getenv("FTL_WORKLOAD");
    if (!workload_name) workload_name = "hotcold";
    uint32_t n_writes = LBA_COUNT * 3;
    const char *nw_env = getenv("FTL_N_WRITES");
    if (nw_env) n_writes = (uint32_t)strtoul(nw_env, NULL, 10);
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0) base_seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seeds") == 0) n_seeds = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--n-writes") == 0) n_writes = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--workload") == 0) workload_name = argv[++i];
    }
    if (n_seeds == 0 || n_seeds > 50) {
        fprintf(stderr, "--seeds must be between 1 and 50\n");
        return 2;
    }

    WorkloadType wl;
    if (strcmp(workload_name, "hotcold") == 0) wl = WL_HOTCOLD;
    else if (strcmp(workload_name, "shifting_hot") == 0) wl = WL_SHIFTING_HOT;
    else if (strcmp(workload_name, "random") == 0) wl = WL_RANDOM;
    else if (strcmp(workload_name, "sequential") == 0) wl = WL_SEQ;
    else {
        fprintf(stderr, "Unknown workload '%s' (use hotcold, shifting_hot, random, sequential)\n", workload_name);
        return 2;
    }

    printf("=== FTL-RL Benchmark ===\n");
    printf("LBA_COUNT=%u  N_WRITES=%u  WORKLOAD=%s\n\n",
           LBA_COUNT, n_writes, workload_name);

    BenchResult results[160];
    int         n_res = 0;

    bool skip_baselines = (getenv("FTL_SKIP_BASELINES") != NULL);

    if (!skip_baselines) {
        for (uint32_t s = 0; s < n_seeds; s++) {
            uint64_t seed = base_seed + s;
            printf("--- Baselines (seed=%llu) ---\n", (unsigned long long)seed);
            results[n_res++] = run_bench(GC_POLICY_GREEDY, wl, n_writes,
                                          "greedy", seed, false);
            results[n_res++] = run_bench(GC_POLICY_RANDOM, wl, n_writes,
                                          "random", seed, false);
            results[n_res++] = run_bench(GC_POLICY_COST_BENEFIT, wl, n_writes,
                                          "cost_benefit", seed, false);
        }
    }

    /* 3. RL (only if --rl flag given; agent must be running separately) */
    if (use_rl) {
        printf("--- RL (PPO) GC ---\n");
        if (ipc_open_server() < 0) {
            fprintf(stderr, "IPC init failed\n");
            return 1;
        }
        const char *seed_env = getenv("FTL_SEED");
        uint64_t rl_seed = seed_env ? strtoull(seed_env, NULL, 10) : base_seed;
        results[n_res++] = run_bench(GC_POLICY_RL, wl, n_writes,
                                      "ppo", rl_seed, true);
        ipc_close_server();
        printf("\n");
    }

    /* save results */
    if (n_res > 0) {
        if (mkdir("results") != 0 && errno != EEXIST) {
            perror("mkdir");
        }
        save_csv    (results, n_res, "results/waf_curves.csv");
        save_summary(results, n_res, "results/summary.csv");
    }

    printf("\n=== Summary ===\n");
    for (int i = 0; i < n_res; i++)
        printf("  %-12s seed=%llu WAF=%.4f GC_runs=%lu erase_sd=%.4f range=%u..%u\n",
            results[i].name,
            (unsigned long long)results[i].seed,
            results[i].final_waf,
            (unsigned long)results[i].total_gc_runs,
            results[i].erase_sd,
            results[i].erase_min,
            results[i].erase_max);

    return 0;
}
