#ifndef CONFIG_H
#define CONFIG_H

#define WARP_SIZE 32
#define tile_M 16
#define tile_K 8
#define tile_N 8

// Default to GPU 0. You can override at compile time, e.g. -DDEV_ID=2.
#ifndef DEV_ID
#define DEV_ID 0
#endif


#define HMMA1688(RD0, RD1, RD2, RD3, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1, RC2, RC3)  \
  asm volatile(                                            \
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "   \
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};" \
    : "=f"(RD0), "=f"(RD1), "=f"(RD2), "=f"(RD3)            \
    : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3),               \
      "r"(RB0), "r"(RB1),                                   \
      "f"(RC0), "f"(RC1), "f"(RC2), "f"(RC3))           


#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16  \
    {%0, %1, %2, %3}, [%4];"                              \
    : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)              \
    : "r"(addr))

#define FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])




#endif
