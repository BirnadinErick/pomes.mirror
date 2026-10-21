use embassy_executor::Spawner;
use embassy_sync::{
    blocking_mutex::raw::CriticalSectionRawMutex, channel::Channel,
    signal::Signal,
};
use embedded_io_async::Write;
use esp_hal::{
    uart::{UartRx, UartTx},
    Async,
};
use postcard::accumulator::{CobsAccumulator, FeedResult};

use crate::protocol::Message;

const TX_BUF_SIZE: usize = 300;

static TX_QUEUE: Channel<CriticalSectionRawMutex, Message, 4> = Channel::new();
static RX_QUEUE: Channel<CriticalSectionRawMutex, Message, 4> = Channel::new();
static ACK_SIGNAL: Signal<CriticalSectionRawMutex, ()> = Signal::new();

#[embassy_executor::task]
async fn writer(mut tx: UartTx<'static, Async>) {
    let mut tx_buf = [0u8; TX_BUF_SIZE];

    loop {
        let msg = TX_QUEUE.receive().await;

        let frames = match postcard::to_slice_cobs(&msg, &mut tx_buf) {
            Ok(fs) => fs,
            Err(_) => panic!("Failed to decode to frames!"),
        };

        if tx.write_all(frames).await.is_err() {
            panic!("Failed to write to FIFO!");
        }

        if tx.flush_async().await.is_err() {
            panic!("Failed to flush to FIFO!");
        }
    }
}

#[embassy_executor::task]
async fn reader(mut rx: UartRx<'static, Async>) {
    let mut chunk = [0u8; 64];
    let mut acc: CobsAccumulator<256> = CobsAccumulator::new();

    loop {
        let Ok(n) = rx.read_async(&mut chunk).await else {
            continue;
        };
        let mut window = &chunk[..n];

        while !window.is_empty() {
            window = match acc.feed::<Message>(window) {
                FeedResult::Consumed => break,
                FeedResult::OverFull(r) | FeedResult::DeserError(r) => r,
                FeedResult::Success { data, remaining } => {
                    match data {
                        Message::Ack => {
                            ACK_SIGNAL.signal(());
                        }
                        other => RX_QUEUE.send(other).await,
                    }

                    remaining
                }
            };
        }
    }
}

pub fn listen(
    spawner: &Spawner,
    tx: UartTx<'static, Async>,
    rx: UartRx<'static, Async>,
) {
    spawner.spawn(reader(rx).unwrap());
    spawner.spawn(writer(tx).unwrap());
}

pub async fn send(msg: Message) {
    TX_QUEUE.send(msg).await;
}

pub async fn recv() -> Message {
    RX_QUEUE.receive().await
}

pub async fn wait_ack() {
    ACK_SIGNAL.wait().await;
}
