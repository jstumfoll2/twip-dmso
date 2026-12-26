/* The STM32F103 registers this firmware uses, from ST reference manual RM0008. */
#ifndef STM32F103_H
#define STM32F103_H

#include <stdint.h>

#define REG(addr) (*(volatile uint32_t *)(addr))

typedef struct { volatile uint32_t CRL, CRH, IDR, ODR, BSRR, BRR, LCKR; } gpio_t;
typedef struct {
    volatile uint32_t CR1, CR2, SMCR, DIER, SR, EGR, CCMR1, CCMR2, CCER, CNT, PSC, ARR, RCR;
    volatile uint32_t CCR1, CCR2, CCR3, CCR4, BDTR, DCR, DMAR;
} tim_t;
typedef struct { volatile uint32_t SR, DR, BRR, CR1, CR2, CR3, GTPR; } usart_t;
typedef struct { volatile uint32_t CCR, CNDTR, CPAR, CMAR, _r; } dma_ch_t;
typedef struct {
    volatile uint32_t SR, CR1, CR2, SMPR1, SMPR2, JOFR[4], HTR, LTR, SQR1, SQR2, SQR3, JSQR, JDR[4], DR;
} adc_t;

#define GPIOA ((gpio_t *)0x40010800)
#define GPIOB ((gpio_t *)0x40010C00)
#define GPIOC ((gpio_t *)0x40011000)
#define GPIOD ((gpio_t *)0x40011400)
#define TIM3 ((tim_t *)0x40000400)
#define TIM4 ((tim_t *)0x40000800)
#define TIM6 ((tim_t *)0x40001000)
#define TIM8 ((tim_t *)0x40013400)
#define USART1 ((usart_t *)0x40013800)
#define UART5 ((usart_t *)0x40005000)
#define ADC1 ((adc_t *)0x40012400)
#define DMA1_ISR REG(0x40020000)
#define DMA1_IFCR REG(0x40020004)
#define DMA1_CH4 ((dma_ch_t *)0x40020044)

#define RCC_CR REG(0x40021000)
#define RCC_CFGR REG(0x40021004)
#define RCC_CIR REG(0x40021008)
#define RCC_AHBENR REG(0x40021014)
#define RCC_APB2ENR REG(0x40021018)
#define RCC_APB1ENR REG(0x4002101C)
#define RCC_CSR REG(0x40021024)
#define AFIO_MAPR REG(0x40010004)

#define FLASH_ACR REG(0x40022000)
#define FLASH_KEYR REG(0x40022004)
#define FLASH_SR REG(0x4002200C)
#define FLASH_CR REG(0x40022010)
#define FLASH_AR REG(0x40022014)

#define IWDG_KR REG(0x40003000)
#define IWDG_PR REG(0x40003004)
#define IWDG_RLR REG(0x40003008)
#define IWDG_SR REG(0x4000300C)
#define DBGMCU_CR REG(0xE0042004)

#define NVIC_ISER(n) REG(0xE000E100 + 4 * (n))
#define NVIC_IPR(irq) (*(volatile uint8_t *)(0xE000E400 + (irq)))
#define SCB_VTOR REG(0xE000ED08)
#define SCB_AIRCR REG(0xE000ED0C)
#define SYST_CSR REG(0xE000E010)
#define DEMCR REG(0xE000EDFC)
#define DWT_CTRL REG(0xE0001000)
#define DWT_CYCCNT REG(0xE0001004)

enum { IRQ_DMA1_CH4 = 14, IRQ_USART1 = 37, IRQ_UART5 = 53, IRQ_TIM6 = 54, IRQ_COUNT = 60 };

#endif
