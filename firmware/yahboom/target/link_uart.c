#include "link_uart.h"

#include "board.h"
#include "stm32f103.h"

#define TX_SIZE 2048u
static uint8_t tx[TX_SIZE];
static volatile uint32_t tx_head, tx_tail, tx_busy, dropped;

static char rx[2][80];
static volatile uint32_t rx_len, rx_buf;
static volatile bool rx_ready;

void link_init(void)
{
    USART1->BRR = (CPU_HZ + LINK_BAUD / 2) / LINK_BAUD;
    USART1->CR3 = 1u << 7;                                   /* DMA transmit */
    USART1->CR1 = (1u << 13) | (1u << 5) | (1u << 3) | (1u << 2); /* on, RX interrupt, TX, RX */
    DMA1_CH4->CPAR = (uint32_t)&USART1->DR;
    NVIC_IPR(IRQ_USART1) = 0x00;
    NVIC_IPR(IRQ_DMA1_CH4) = 0x80;
    NVIC_ISER(IRQ_DMA1_CH4 / 32) = 1u << (IRQ_DMA1_CH4 % 32);
    NVIC_ISER(IRQ_USART1 / 32) = 1u << (IRQ_USART1 % 32);
}

/* Call with interrupts off. */
static void tx_kick(void)
{
    if (tx_busy || tx_head == tx_tail)
        return;
    uint32_t from = tx_tail % TX_SIZE, n = tx_head - tx_tail;
    if (n > TX_SIZE - from)
        n = TX_SIZE - from;
    tx_busy = n;
    DMA1_CH4->CCR = 0;
    DMA1_CH4->CMAR = (uint32_t)&tx[from];
    DMA1_CH4->CNDTR = n;
    DMA1_CH4->CCR = (1u << 7) | (1u << 4) | (1u << 1) | 1; /* from memory, increment, done interrupt */
}

void DMA1_CH4_IRQHandler(void)
{
    irq_off();
    DMA1_IFCR = 0xFu << 12;
    tx_tail += tx_busy;
    tx_busy = 0;
    tx_kick();
    irq_on();
}

static uint16_t crc16(uint16_t c, uint8_t b)
{
    c ^= (uint16_t)(b << 8);
    for (int i = 0; i < 8; i++)
        c = (uint16_t)(c & 0x8000 ? (c << 1) ^ 0x1021 : c << 1);
    return c;
}

bool link_send(uint8_t type, const void *payload, uint8_t len)
{
    const uint8_t *p = payload;
    uint16_t crc = crc16(crc16(0xFFFF, type), len);
    for (int i = 0; i < len; i++)
        crc = crc16(crc, p[i]);
    uint32_t primask;
    __asm volatile("mrs %0, primask" : "=r"(primask));
    irq_off();
    bool ok = TX_SIZE - (tx_head - tx_tail) >= len + 6u;
    if (ok) {
        const uint8_t head[4] = {0xA5, 0x5A, type, len}, tail[2] = {(uint8_t)crc, (uint8_t)(crc >> 8)};
        uint32_t h = tx_head;
        for (int i = 0; i < 4; i++) tx[h++ % TX_SIZE] = head[i];
        for (int i = 0; i < len; i++) tx[h++ % TX_SIZE] = p[i];
        for (int i = 0; i < 2; i++) tx[h++ % TX_SIZE] = tail[i];
        tx_head = h;
        tx_kick();
    } else {
        dropped++;
    }
    if (!primask)
        irq_on();
    return ok;
}

uint32_t link_dropped(void) { return dropped; }

void USART1_IRQHandler(void)
{
    uint32_t sr = USART1->SR;
    char c = (char)USART1->DR; /* reading SR then DR also clears an overrun */
    if (!(sr & (1u << 5)))
        return;
    if (c == '\n' || c == '\r') {
        if (rx_len && !rx_ready) {
            rx[rx_buf][rx_len] = 0;
            rx_buf ^= 1;
            rx_ready = true;
        }
        rx_len = 0;
    } else if (rx_len < sizeof rx[0] - 1) {
        rx[rx_buf][rx_len++] = c;
    }
}

char *link_line(void)
{
    static char line[80];
    if (!rx_ready)
        return 0;
    for (unsigned i = 0; i < sizeof line; i++)
        line[i] = rx[rx_buf ^ 1][i];
    rx_ready = false;
    return line;
}
