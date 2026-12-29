package com.twip.robot;

import android.annotation.SuppressLint;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothSocket;
import android.os.Handler;
import android.os.Looper;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

/** Classic Bluetooth serial modules (HC-05, HC-06), paired in Android's settings first. */
@SuppressLint("MissingPermission") // MainActivity asks before it connects
final class ClassicLink implements Link {
    private static final UUID SERIAL = UUID.fromString("00001101-0000-1000-8000-00805f9b34fb");

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Listener listener;
    private final Outbox out = new Outbox();
    private final Thread writer = new Thread(this::write, "robot-write");
    private volatile BluetoothSocket socket;
    private volatile boolean closed;

    ClassicLink(BluetoothDevice device, Listener listener) {
        this.listener = listener;
        new Thread(() -> run(device), "robot-read").start();
    }

    private void run(BluetoothDevice device) {
        try {
            socket = device.createRfcommSocketToServiceRecord(SERIAL);
            socket.connect();
            if (closed) {
                socket.close();
                return;
            }
            writer.start();
            main.post(() -> { if (!closed) listener.onOpen(); });
            InputStream in = socket.getInputStream();
            Protocol.Lines lines = new Protocol.Lines();
            byte[] buf = new byte[256];
            for (int n; (n = in.read(buf)) >= 0; ) {
                Protocol.Status s = lines.add(buf, n);
                if (s != null) main.post(() -> { if (!closed) listener.onStatus(s); });
            }
            lost();
        } catch (IOException e) {
            lost();
        }
    }

    private void write() {
        try {
            for (;;) socket.getOutputStream().write(out.take().getBytes(StandardCharsets.US_ASCII));
        } catch (IOException e) {
            lost();
        } catch (InterruptedException e) {
            // closed
        }
    }

    private void lost() {
        main.post(() -> {
            if (closed) return;
            close();
            listener.onClosed("Could not reach the robot");
        });
    }

    @Override public void drive(String line) { out.drive(line); }

    @Override public void urgent(String line) { out.urgent(line); }

    @Override public void close() {
        closed = true;
        writer.interrupt();
        BluetoothSocket s = socket;
        if (s != null) new Thread(() -> {
            try {
                s.close();
            } catch (IOException e) {
                // already gone
            }
        }).start();
    }
}
