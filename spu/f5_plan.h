#ifndef PXVC_F5_PLAN_H
#define PXVC_F5_PLAN_H
#define F5_LAYER     1u
#define F5_NEXT      2u
#define F5_COPYRES   4u
#define F5_SKIPWO    8u
#define F5_RAWFFN    16u
#define F5_MODE_MASK 0x1Fu
static inline int f5_mode_ok(unsigned int mode) {
    if (mode & ~F5_MODE_MASK) return 0;
    if ((mode & F5_SKIPWO) && !(mode & F5_LAYER)) return 0;
    if ((mode & F5_RAWFFN) && ((mode & (F5_LAYER | F5_SKIPWO)) != (F5_LAYER | F5_SKIPWO))) return 0;
    return mode != 0u;
}
static inline int f5_run_layer(unsigned int mode) { return (mode & F5_LAYER) != 0u; }
static inline int f5_run_wo(unsigned int mode)    { return (mode & F5_LAYER) != 0u && (mode & F5_SKIPWO) == 0u; }
static inline int f5_run_next(unsigned int mode)  { return (mode & F5_NEXT) != 0u; }
#endif
