// See LICENSE for license details.
#ifndef _PINMUX_H
#define _PINMUX_H

#ifdef __cplusplus
extern "C" {
#endif

#include "sys_defs.h"

/*
 * Alkaid does not have a standalone pinmux register block.  The external
 * GPIO0 pins are shared with several peripherals through GPIO0.IOFCFG:
 *
 *   IOFCFG bit = 0: the pin is driven/read as a normal GPIO0 pin.
 *   IOFCFG bit = 1: the pin is connected to the peripheral function listed
 *                   below.  Direction is then controlled by the peripheral
 *                   mux logic in hardware.
 *
 * GPIO0 pin map:
 *
 *   GPIO0[0]   PWM timer channel 0 output bit 0
 *   GPIO0[1]   PWM timer channel 0 output bit 1
 *   GPIO0[2]   PWM timer channel 0 output bit 2
 *   GPIO0[3]   PWM timer channel 0 output bit 3
 *
 *   GPIO0[4]   PWM timer channel 1 output bit 0
 *   GPIO0[5]   PWM timer channel 1 output bit 1
 *   GPIO0[6]   PWM timer channel 1 output bit 2
 *   GPIO0[7]   PWM timer channel 1 output bit 3
 *
 *   GPIO0[8]   PWM timer channel 2 output bit 0
 *   GPIO0[9]   PWM timer channel 2 output bit 1
 *   GPIO0[10]  PWM timer channel 2 output bit 2
 *   GPIO0[11]  PWM timer channel 2 output bit 3
 *
 *   GPIO0[12]  PWM timer channel 3 output bit 0
 *   GPIO0[13]  PWM timer channel 3 output bit 1
 *   GPIO0[14]  PWM timer channel 3 output bit 2
 *   GPIO0[15]  PWM timer channel 3 output bit 3
 *
 *   GPIO0[16]  UART1 RX input
 *   GPIO0[17]  UART1 TX output
 *
 *   GPIO0[18]  I2C0 SCL bidirectional open-drain line
 *   GPIO0[19]  I2C0 SDA bidirectional open-drain line
 *
 *   GPIO0[20]  I2C1 SCL bidirectional open-drain line
 *   GPIO0[21]  I2C1 SDA bidirectional open-drain line
 *
 *   GPIO0[22]  SPI0 SCK output
 *   GPIO0[23]  SPI0 CSN0 output
 *   GPIO0[24]  SPI0 CSN1 output
 *   GPIO0[25]  SPI0 CSN2 output
 *   GPIO0[26]  SPI0 CSN3 output
 *   GPIO0[27]  SPI0 DQ0, output-enable controlled by SPI0
 *   GPIO0[28]  SPI0 DQ1, output-enable controlled by SPI0
 *   GPIO0[29]  SPI0 DQ2, output-enable controlled by SPI0
 *   GPIO0[30]  SPI0 DQ3, output-enable controlled by SPI0
 *
 *   GPIO0[31]  Normal GPIO0 only.  There is no alternate function.
 */

#define PINMUX_GPIO0_PIN(n)       (1UL << (n))

#define PINMUX_GPIO0_PWM_CH0_MASK (PINMUX_GPIO0_PIN(0)  | PINMUX_GPIO0_PIN(1)  | \
                                   PINMUX_GPIO0_PIN(2)  | PINMUX_GPIO0_PIN(3))
#define PINMUX_GPIO0_PWM_CH1_MASK (PINMUX_GPIO0_PIN(4)  | PINMUX_GPIO0_PIN(5)  | \
                                   PINMUX_GPIO0_PIN(6)  | PINMUX_GPIO0_PIN(7))
#define PINMUX_GPIO0_PWM_CH2_MASK (PINMUX_GPIO0_PIN(8)  | PINMUX_GPIO0_PIN(9)  | \
                                   PINMUX_GPIO0_PIN(10) | PINMUX_GPIO0_PIN(11))
#define PINMUX_GPIO0_PWM_CH3_MASK (PINMUX_GPIO0_PIN(12) | PINMUX_GPIO0_PIN(13) | \
                                   PINMUX_GPIO0_PIN(14) | PINMUX_GPIO0_PIN(15))
#define PINMUX_GPIO0_PWM_MASK     (PINMUX_GPIO0_PWM_CH0_MASK | PINMUX_GPIO0_PWM_CH1_MASK | \
                                   PINMUX_GPIO0_PWM_CH2_MASK | PINMUX_GPIO0_PWM_CH3_MASK)

#define PINMUX_GPIO0_UART1_RX     PINMUX_GPIO0_PIN(16)
#define PINMUX_GPIO0_UART1_TX     PINMUX_GPIO0_PIN(17)
#define PINMUX_GPIO0_UART1_MASK   (PINMUX_GPIO0_UART1_RX | PINMUX_GPIO0_UART1_TX)

#define PINMUX_GPIO0_I2C0_SCL     PINMUX_GPIO0_PIN(18)
#define PINMUX_GPIO0_I2C0_SDA     PINMUX_GPIO0_PIN(19)
#define PINMUX_GPIO0_I2C0_MASK    (PINMUX_GPIO0_I2C0_SCL | PINMUX_GPIO0_I2C0_SDA)

#define PINMUX_GPIO0_I2C1_SCL     PINMUX_GPIO0_PIN(20)
#define PINMUX_GPIO0_I2C1_SDA     PINMUX_GPIO0_PIN(21)
#define PINMUX_GPIO0_I2C1_MASK    (PINMUX_GPIO0_I2C1_SCL | PINMUX_GPIO0_I2C1_SDA)

#define PINMUX_GPIO0_SPI0_SCK     PINMUX_GPIO0_PIN(22)
#define PINMUX_GPIO0_SPI0_CSN0    PINMUX_GPIO0_PIN(23)
#define PINMUX_GPIO0_SPI0_CSN1    PINMUX_GPIO0_PIN(24)
#define PINMUX_GPIO0_SPI0_CSN2    PINMUX_GPIO0_PIN(25)
#define PINMUX_GPIO0_SPI0_CSN3    PINMUX_GPIO0_PIN(26)
#define PINMUX_GPIO0_SPI0_DQ0     PINMUX_GPIO0_PIN(27)
#define PINMUX_GPIO0_SPI0_DQ1     PINMUX_GPIO0_PIN(28)
#define PINMUX_GPIO0_SPI0_DQ2     PINMUX_GPIO0_PIN(29)
#define PINMUX_GPIO0_SPI0_DQ3     PINMUX_GPIO0_PIN(30)
#define PINMUX_GPIO0_SPI0_MASK    (PINMUX_GPIO0_SPI0_SCK  | PINMUX_GPIO0_SPI0_CSN0 | \
                                   PINMUX_GPIO0_SPI0_CSN1 | PINMUX_GPIO0_SPI0_CSN2 | \
                                   PINMUX_GPIO0_SPI0_CSN3 | PINMUX_GPIO0_SPI0_DQ0  | \
                                   PINMUX_GPIO0_SPI0_DQ1  | PINMUX_GPIO0_SPI0_DQ2  | \
                                   PINMUX_GPIO0_SPI0_DQ3)

#define PINMUX_GPIO0_IOF_MASK     (PINMUX_GPIO0_PWM_MASK  | PINMUX_GPIO0_UART1_MASK | \
                                   PINMUX_GPIO0_I2C0_MASK | PINMUX_GPIO0_I2C1_MASK  | \
                                   PINMUX_GPIO0_SPI0_MASK)

/*
 * Return selected GPIO0 pins to normal GPIO mode.
 *
 * Example:
 *   pinmux_select_gpio0(PINMUX_GPIO0_UART1_MASK);
 *
 * This clears the corresponding GPIO0.IOFCFG bits.  The pins then use the
 * normal GPIO0 PADOUT/PADDIR/PADIN registers.
 */
int32_t pinmux_select_gpio0(uint32_t mask);

/*
 * Route selected GPIO0 pins to their alternate peripheral function.
 *
 * The mask must be built from PINMUX_GPIO0_* masks above.  For user code,
 * prefer the peripheral helpers below unless partial pin selection is needed.
 */
int32_t pinmux_select_gpio0_iof(uint32_t mask);

/* Read the raw GPIO0.IOFCFG register value.  A set bit means IOF mode. */
uint32_t pinmux_get_gpio0_iof(void);

/*
 * Route GPIO0[0:15] to the advanced timer PWM outputs:
 *
 *   GPIO0[0:3]    PWM channel 0 bits [3:0]
 *   GPIO0[4:7]    PWM channel 1 bits [3:0]
 *   GPIO0[8:11]   PWM channel 2 bits [3:0]
 *   GPIO0[12:15]  PWM channel 3 bits [3:0]
 */
int32_t pinmux_select_pwm(void);

/*
 * Route UART1 to GPIO0:
 *
 *   GPIO0[16]  UART1 RX
 *   GPIO0[17]  UART1 TX
 *
 * UART0 is not configured here because UART0 has its own dedicated top-level
 * pins and does not use the GPIO0 IOF mux.
 */
int32_t pinmux_select_uart1(void);

/*
 * Route I2C0 to GPIO0:
 *
 *   GPIO0[18]  I2C0 SCL
 *   GPIO0[19]  I2C0 SDA
 */
int32_t pinmux_select_i2c0(void);

/*
 * Route I2C1 to GPIO0:
 *
 *   GPIO0[20]  I2C1 SCL
 *   GPIO0[21]  I2C1 SDA
 */
int32_t pinmux_select_i2c1(void);

/*
 * Route SPI0 to GPIO0:
 *
 *   GPIO0[22]  SPI0 SCK
 *   GPIO0[23]  SPI0 CSN0
 *   GPIO0[24]  SPI0 CSN1
 *   GPIO0[25]  SPI0 CSN2
 *   GPIO0[26]  SPI0 CSN3
 *   GPIO0[27]  SPI0 DQ0
 *   GPIO0[28]  SPI0 DQ1
 *   GPIO0[29]  SPI0 DQ2
 *   GPIO0[30]  SPI0 DQ3
 */
int32_t pinmux_select_spi0(void);

/*
 * Return every GPIO0 pin that has an alternate function back to GPIO mode.
 * GPIO0[31] is unaffected because it has no alternate function.
 */
int32_t pinmux_select_all_gpio0(void);

#ifdef __cplusplus
}
#endif

#endif /* _PINMUX_H */
