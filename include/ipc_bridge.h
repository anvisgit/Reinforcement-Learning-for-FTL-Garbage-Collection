#ifndef IPC_BRIDGE_H
#define IPC_BRIDGE_H

/* Fixed-size TCP frame exchanged with the Python agent on loopback. */

#include <stdint.h>
#include <stddef.h>

#define IPC_CMD_IDLE     0
#define IPC_CMD_PICK     1
#define IPC_CMD_SHUTDOWN 2

#define IPC_MAX_CAND   64
#define IPC_MAX_FEAT  200

typedef struct __attribute__((packed)) {
    uint32_t command;
    uint32_t n_cand;
    uint32_t cand[IPC_MAX_CAND];
    uint32_t victim;
    uint32_t n_feat;
    float    features[IPC_MAX_FEAT];
    double   reward;
    uint32_t done;
} IPCFrame;

#define IPC_SHM_SIZE sizeof(IPCFrame)

#ifdef __cplusplus
extern "C" {
#endif

/* C-side: open / close TCP listener */
int  ipc_open_server(void);   /* returns fd or -1 */
void ipc_close_server(void);
IPCFrame *ipc_frame(void);    /* pointer to shared frame */

/* Block until Python agent posts victim; returns victim block id */
uint32_t ipc_call_agent(float *features, uint32_t n_feat,
                         uint32_t *cand, uint32_t n_cand,
                         double reward);
int ipc_send_done(double reward);

#ifdef __cplusplus
}
#endif

#endif /* IPC_BRIDGE_H */
