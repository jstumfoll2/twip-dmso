package com.twip.robot;

import android.annotation.SuppressLint;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothGatt;
import android.bluetooth.BluetoothGattCallback;
import android.bluetooth.BluetoothGattCharacteristic;
import android.bluetooth.BluetoothGattDescriptor;
import android.bluetooth.BluetoothGattService;
import android.bluetooth.BluetoothProfile;
import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.UUID;

/** Bluetooth Low Energy serial modules: one characteristic to write, one that notifies. */
@SuppressLint("MissingPermission") // MainActivity asks before it connects
@SuppressWarnings("deprecation") // the replacements need Android 13
final class BleLink extends BluetoothGattCallback implements Link {
    private static final UUID CCCD = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");
    /** Characteristics of the common serial modules, best first. */
    private static final String[] WRITE = {"0000ffe1", "0000ffe9", "0000fff2", "0000ffe2", "6e400002", "0000ae01"};
    private static final String[] NOTIFY = {"0000ffe1", "0000ffe4", "0000fff1", "6e400003", "0000ae02"};
    private static final int CAN_WRITE = BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_WRITE_NO_RESPONSE;
    private static final int CAN_NOTIFY = BluetoothGattCharacteristic.PROPERTY_NOTIFY | BluetoothGattCharacteristic.PROPERTY_INDICATE;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Listener listener;
    private final Outbox out = new Outbox();
    private final Protocol.Lines lines = new Protocol.Lines();
    private final BluetoothGatt gatt;
    private BluetoothGattCharacteristic write; // null until the link is ready
    private boolean busy, closed;

    BleLink(Context context, BluetoothDevice device, Listener listener) {
        this.listener = listener;
        gatt = device.connectGatt(context, false, this, BluetoothDevice.TRANSPORT_LE);
        main.postDelayed(() -> {
            if (write == null) fail("No answer. Is the robot on, and not connected to another phone?");
        }, 12000);
    }

    @Override public void drive(String line) {
        out.drive(line);
        main.post(this::pump);
    }

    @Override public void urgent(String line) {
        out.urgent(line);
        main.post(this::pump);
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        gatt.disconnect();
        gatt.close();
    }

    private void fail(String why) {
        if (closed) return;
        close();
        listener.onClosed(why);
    }

    private void pump() {
        if (closed || busy || write == null) return;
        String s = out.poll();
        if (s == null) return;
        write.setValue(s.getBytes(StandardCharsets.US_ASCII)); // always under the 20 bytes of one packet
        busy = gatt.writeCharacteristic(write);
        if (!busy && !s.startsWith("D")) { // refused: a STOP must not get lost
            out.urgent(s);
            main.postDelayed(this::pump, 20);
        }
    }

    @Override public void onConnectionStateChange(BluetoothGatt g, int status, int state) {
        if (state == BluetoothProfile.STATE_CONNECTED) g.discoverServices();
        else if (state == BluetoothProfile.STATE_DISCONNECTED) main.post(() -> fail("The robot disconnected"));
    }

    @Override public void onServicesDiscovered(BluetoothGatt g, int status) {
        main.post(() -> {
            if (closed) return;
            BluetoothGattCharacteristic w = pick(g.getServices(), WRITE, CAN_WRITE);
            BluetoothGattCharacteristic n = pick(g.getServices(), NOTIFY, CAN_NOTIFY);
            if (w == null) {
                fail("This is not a serial module");
                return;
            }
            boolean quick = (w.getProperties() & BluetoothGattCharacteristic.PROPERTY_WRITE_NO_RESPONSE) != 0;
            w.setWriteType(quick ? BluetoothGattCharacteristic.WRITE_TYPE_NO_RESPONSE : BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT);
            BluetoothGattDescriptor d = n == null ? null : n.getDescriptor(CCCD);
            if (n != null) g.setCharacteristicNotification(n, true);
            if (d != null) {
                boolean notify = (n.getProperties() & BluetoothGattCharacteristic.PROPERTY_NOTIFY) != 0;
                d.setValue(notify ? BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE : BluetoothGattDescriptor.ENABLE_INDICATION_VALUE);
                busy = g.writeDescriptor(d); // the first command waits for this
            }
            write = w;
            listener.onOpen();
        });
    }

    static BluetoothGattCharacteristic pick(List<BluetoothGattService> services, String[] known, int property) {
        for (String k : known)
            for (BluetoothGattService s : services)
                for (BluetoothGattCharacteristic c : s.getCharacteristics())
                    if (c.getUuid().toString().startsWith(k) && (c.getProperties() & property) != 0) return c;
        for (BluetoothGattService s : services) {
            if (s.getUuid().toString().matches("0000(18|00)..-0000-1000-8000-00805f9b34fb")) continue; // standard services
            for (BluetoothGattCharacteristic c : s.getCharacteristics())
                if ((c.getProperties() & property) != 0) return c;
        }
        return null;
    }

    private void sent() {
        main.post(() -> {
            busy = false;
            pump();
        });
    }

    @Override public void onDescriptorWrite(BluetoothGatt g, BluetoothGattDescriptor d, int status) { sent(); }

    @Override public void onCharacteristicWrite(BluetoothGatt g, BluetoothGattCharacteristic c, int status) { sent(); }

    @Override public void onCharacteristicChanged(BluetoothGatt g, BluetoothGattCharacteristic c) {
        byte[] data = c.getValue();
        if (data == null) return;
        Protocol.Status s = lines.add(data, data.length);
        if (s != null) main.post(() -> { if (!closed) listener.onStatus(s); });
    }
}
