#![no_std]

use embassy_sync::{blocking_mutex::raw::NoopRawMutex, signal::Signal};
use esp_hal::{
    Async,
    clock::CpuClock,
    gpio::interconnect::{PeripheralInput, PeripheralOutput},
    peripherals::{Peripherals, SW_INTERRUPT, TIMG0},
    timer::timg::TimerGroup,
    uart::{AtCmdConfig, Config, Instance, RxConfig, Uart, UartRx, UartTx},
};
use log::{debug, error, info};
use static_cell::StaticCell;

pub const READ_BUF_SIZE: usize = 64;
pub const AT_CMD: u8 = 0x04;

/// Panic handler + app descriptor, invoked once per binary.
#[macro_export]
macro_rules! firmware_boilerplate {
    () => {
        #[panic_handler]
        fn panic(info: &core::panic::PanicInfo) -> ! {
            log::error!("{}", info);
            loop {}
        }

        esp_bootloader_esp_idf::esp_app_desc!();
    };
}
pub fn init_hal() -> Peripherals {
    esp_println::logger::init_logger_from_env();

    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    esp_hal::init(config)
}

#[inline(always)]
pub fn bootstrap_pins(peripherals: &Peripherals) {
    // The following pins are used to bootstrap the chip. They are available
    // for use, but check the datasheet of the module for more information on them.
    // - GPIO0
    // - GPIO45
    // - GPIO46
    // These GPIO pins are in use by some feature of the module and should not be used.
    let _ = peripherals.GPIO27;
    let _ = peripherals.GPIO28;
    let _ = peripherals.GPIO29;
    let _ = peripherals.GPIO30;
    let _ = peripherals.GPIO31;
    let _ = peripherals.GPIO32;
}

#[inline(always)]
pub fn init_rtos(timg0: TIMG0<'static>, sw_int: SW_INTERRUPT<'static>) {
    let timg0 = TimerGroup::new(timg0);
    let sw_interrupt = esp_hal::interrupt::software::SoftwareInterruptControl::new(sw_int);
    esp_rtos::start(timg0.timer0, sw_interrupt.software_interrupt0);
}

#[embassy_executor::task]
pub async fn reader(mut rx: UartRx<'static, Async>, signal: &'static Signal<NoopRawMutex, usize>) {
    debug!("Spawned Reader");
    const MAX_BUFFER_SIZE: usize = 10 * READ_BUF_SIZE + 16;

    let mut rbuf: [u8; MAX_BUFFER_SIZE] = [0u8; MAX_BUFFER_SIZE];
    let mut offset = 0;
    loop {
        let r = embedded_io_async::Read::read(&mut rx, &mut rbuf[offset..]).await;
        match r {
            Ok(len) => {
                offset += len;
                info!("Read: {len}, data: {:?}", &rbuf[..offset]);
                offset = 0;
                signal.signal(len);
            }
            Err(e) => error!("RX Error: {:?}", e),
        }
    }
}

pub fn init_uart<'d>(
    uart: impl Instance + 'd,
    rx: impl PeripheralInput<'d>,
    tx: impl PeripheralOutput<'d>,
    buf_size: u16,
    at_cmd: u8,
) -> (UartRx<'d, Async>, UartTx<'d, Async>) {
    let config = Config::default().with_rx(RxConfig::default().with_fifo_full_threshold(buf_size));

    let mut uart = Uart::new(uart, config)
        .unwrap()
        .with_tx(tx)
        .with_rx(rx)
        .into_async();
    uart.set_at_cmd(AtCmdConfig::default().with_cmd_char(at_cmd));

    let pins = uart.split();
    pins
}

pub fn create_signal() -> &'static Signal<NoopRawMutex, usize> {
    static SIGNAL: StaticCell<Signal<NoopRawMutex, usize>> = StaticCell::new();
    SIGNAL.init(Signal::new())
}
