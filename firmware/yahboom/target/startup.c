#include "app.h"
#include "board.h"
#include "stm32f103.h"

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
int main(void);
void TIM6_IRQHandler(void);
void USART1_IRQHandler(void);
void DMA1_CH4_IRQHandler(void);
void UART5_IRQHandler(void);

void Reset_Handler(void)
{
    /* The ROM bootloader's "go" command jumps here with its own settings in place. */
    irq_off();
    SYST_CSR = 0;
    SCB_VTOR = 0x08000000;
    uint32_t *s = &_sidata, *d = &_sdata;
    while (d < &_edata) *d++ = *s++;
    for (d = &_sbss; d < &_ebss;) *d++ = 0;
    main();
    for (;;) {}
}

int main(void)
{
    app_init();
    for (;;) app_poll();
}

/* Any unexpected exception: motors off, then wait for the watchdog to reset the board. */
static void Fault_Handler(void)
{
    irq_off();
    motors_kill();
    for (;;) {}
}

typedef void (*vector_t)(void);
__attribute__((section(".vectors"), used)) static const vector_t vectors[16 + IRQ_COUNT] = {
    [0] = (vector_t)&_estack,
    [1] = Reset_Handler,
    [2 ... 15 + IRQ_DMA1_CH4] = Fault_Handler,
    [17 + IRQ_DMA1_CH4 ... 15 + IRQ_USART1] = Fault_Handler,
    [17 + IRQ_USART1 ... 15 + IRQ_UART5] = Fault_Handler,
    [17 + IRQ_TIM6 ... 15 + IRQ_COUNT] = Fault_Handler,
    [16 + IRQ_DMA1_CH4] = DMA1_CH4_IRQHandler,
    [16 + IRQ_USART1] = USART1_IRQHandler,
    [16 + IRQ_UART5] = UART5_IRQHandler,
    [16 + IRQ_TIM6] = TIM6_IRQHandler,
};
