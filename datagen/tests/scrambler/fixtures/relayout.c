#include <stdint.h>

volatile uint32_t global_var = 0x11223344u;
volatile uint32_t result;
volatile uint32_t observed;

/* Freestanding real C code: M arithmetic plus a relocated global access. */
__attribute__((noinline, section(".text.worker")))
uint32_t compute(uint32_t value) {
    return (value * 3u) ^ global_var;
}
