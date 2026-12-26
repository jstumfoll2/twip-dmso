# TWIP firmware for the Yahboom SBR-STM32 (STM32F103RCT6).
#
#   make            build/twip.bin
#   make flash      write it over USB (PORT=/dev/ttyUSB0)
#   make id         ask the bootloader who it is (writes nothing)
#   make backup     read what is on the board now into backup/factory.bin
#   make restore    write that copy back
#   make swd        write it with an ST-Link instead (needs openocd)

CROSS ?= arm-none-eabi-
CC    := $(CROSS)gcc
PORT  ?= /dev/ttyUSB0
B     := build
WARN  ?=          # CI sets -Werror

SRC := core/twip_core.c core/design.c target/startup.c target/board.c target/link_uart.c target/app.c
OBJ := $(SRC:%.c=$(B)/%.o)

CFLAGS := -mcpu=cortex-m3 -mthumb -O2 -g -std=gnu11 -Wall -Wextra -Wshadow -Wdouble-promotion $(WARN) \
          -ffunction-sections -fdata-sections -fno-common -ffp-contract=off -Icore -Itarget -MMD -MP
LDFLAGS := -mcpu=cortex-m3 -mthumb -nostartfiles -Ttarget/link.ld -Wl,--gc-sections,-Map=$(B)/twip.map \
           --specs=nano.specs --specs=nosys.specs

all: $(B)/twip.bin

$(B)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(B)/twip.elf: $(OBJ) target/link.ld
	$(CC) $(LDFLAGS) $(OBJ) -lm -o $@
	$(CROSS)size $@

$(B)/twip.bin: $(B)/twip.elf
	$(CROSS)objcopy -O binary $< $@

# Auto-download circuit (schematic YB-EST01): RTS asserted raises BOOT0, and DTR released
# while RTS is asserted pulls RESET low.  Entry: reset with BOOT0 high.  Exit: reset, then
# release both.  The "&" and "," separators are stm32flash's "no delay" and "100 ms".
BOOT := -i 'rts&-dtr,dtr,:rts&-dtr,-rts&dtr' -R

id:
	stm32flash -b 115200 $(BOOT) $(PORT)

flash: $(B)/twip.bin
	stm32flash -b 115200 $(BOOT) -v -w $< $(PORT)

backup:
	@mkdir -p backup
	@test ! -e backup/factory.bin || { echo "backup/factory.bin exists, not overwriting it"; exit 1; }
	stm32flash -b 115200 $(BOOT) -r backup/factory.tmp $(PORT)
	mv backup/factory.tmp backup/factory.bin

restore: backup/factory.bin
	stm32flash -b 115200 $(BOOT) -v -w $< $(PORT)

swd: $(B)/twip.elf
	openocd -f interface/stlink.cfg -f target/stm32f1x.cfg -c "program $< verify reset exit"

clean:
	rm -rf $(B)

.PHONY: all id flash backup restore swd clean
-include $(OBJ:.o=.d)
