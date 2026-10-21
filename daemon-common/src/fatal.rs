use core::sync::atomic::{AtomicBool, Ordering};
use esp_hal::{
    delay::Delay,
    peripherals::{GPIO18, RMT},
    rmt::Rmt,
    time::Rate,
};
use esp_hal_smartled::{SmartLedsAdapter, smart_led_buffer};
use smart_leds::{RGB8, SmartLedsWrite, brightness, colors::*};

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub enum ErrorCode {
    Panic = 1,
    UartWriteFailed = 2,
    AckTimeout = 3,
    DecodeFailed = 4,
}

impl ErrorCode {
    fn color(self) -> RGB8 {
        match self {
            ErrorCode::Panic => RED,
            ErrorCode::UartWriteFailed => ORANGE,
            ErrorCode::AckTimeout => YELLOW,
            ErrorCode::DecodeFailed => PURPLE,
        }
    }
}

static IN_FATAL: AtomicBool = AtomicBool::new(false);

pub fn fatal(code: ErrorCode) -> ! {
    // If the fatal path itself fails or panics, don't recurse: just reset.
    if IN_FATAL.swap(true, Ordering::SeqCst) {
        esp_hal::system::software_reset();
    }

    // The S2 is single core, so a critical section stops anything preempting us.
    critical_section::with(|_| blink(code));

    esp_hal::system::software_reset()
}

fn blink(code: ErrorCode) {
    // SAFETY: we're about to reset, so aliasing the main LED driver is harmless.
    let (rmt, pin) = unsafe { (RMT::steal(), GPIO18::steal()) };
    let rmt = Rmt::new(rmt, Rate::from_mhz(80)).unwrap();
    let mut led = SmartLedsAdapter::new(rmt.channel0, pin, smart_led_buffer!(1));
    let delay = Delay::new();

    for _ in 0..3 {
        for _ in 0..(code as u8) {
            let _ = led.write(brightness([code.color()].into_iter(), 20));
            delay.delay_millis(150);
            let _ = led.write(brightness([BLACK].into_iter(), 20));
            delay.delay_millis(150);
        }
        delay.delay_millis(800);
    }
}
