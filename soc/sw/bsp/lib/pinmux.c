#include "../include/pinmux.h"

static volatile GPIO_TypeDef *const pinmux_gpio0 = (GPIO_TypeDef *)GPIO0_BASE;

int32_t pinmux_select_gpio0(uint32_t mask)
{
    pinmux_gpio0->IOFCFG &= ~mask;
    return 0;
}

int32_t pinmux_select_gpio0_iof(uint32_t mask)
{
    pinmux_gpio0->IOFCFG |= mask;
    return 0;
}

uint32_t pinmux_get_gpio0_iof(void)
{
    return pinmux_gpio0->IOFCFG;
}

int32_t pinmux_select_pwm(void)
{
    return pinmux_select_gpio0_iof(PINMUX_GPIO0_PWM_MASK);
}

int32_t pinmux_select_uart1(void)
{
    return pinmux_select_gpio0_iof(PINMUX_GPIO0_UART1_MASK);
}

int32_t pinmux_select_i2c0(void)
{
    return pinmux_select_gpio0_iof(PINMUX_GPIO0_I2C0_MASK);
}

int32_t pinmux_select_i2c1(void)
{
    return pinmux_select_gpio0_iof(PINMUX_GPIO0_I2C1_MASK);
}

int32_t pinmux_select_spi0(void)
{
    return pinmux_select_gpio0_iof(PINMUX_GPIO0_SPI0_MASK);
}

int32_t pinmux_select_all_gpio0(void)
{
    return pinmux_select_gpio0(PINMUX_GPIO0_IOF_MASK);
}
