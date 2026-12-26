package com.twip.robot;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothManager;
import android.bluetooth.le.BluetoothLeScanner;
import android.bluetooth.le.ScanCallback;
import android.bluetooth.le.ScanResult;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.hardware.input.InputManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.WindowManager;
import android.widget.ArrayAdapter;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

@SuppressLint("MissingPermission") // allowed() is checked before every Bluetooth use
public final class MainActivity extends Activity implements ControlView.Actions, Link.Listener, InputManager.InputDeviceListener {
    private static final int PERIOD_MS = 100;
    private static final float SLOW = 0.4f;

    private final Handler main = new Handler(Looper.getMainLooper());
    private ControlView view;
    private BluetoothAdapter bluetooth;
    private SharedPreferences prefs;

    private Link link;
    private boolean fromMemory; // this attempt went to the remembered robot
    private long openedAt, statusAt;
    private Protocol.Status status;
    private int stopsLeft;

    private int padId = -1;
    private float padForward, padLeft;
    private boolean padFast;

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            send();
            show();
            main.postDelayed(this, PERIOD_MS);
        }
    };

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        view = new ControlView(this, this);
        setContentView(view);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs = getSharedPreferences("robot", MODE_PRIVATE);
        BluetoothManager m = getSystemService(BluetoothManager.class);
        bluetooth = m == null ? null : m.getAdapter();
        getSystemService(InputManager.class).registerInputDeviceListener(this, main);
    }

    @Override protected void onResume() {
        super.onResume();
        main.post(tick);
    }

    /** Leaving the app stops the commands; the robot then stands still by itself. */
    @Override protected void onPause() {
        main.removeCallbacks(tick);
        view.release();
        padForward = padLeft = 0;
        if (link != null) link.drive(Protocol.drive(0, 0));
        super.onPause();
    }

    @Override protected void onDestroy() {
        getSystemService(InputManager.class).unregisterInputDeviceListener(this);
        if (link != null) link.close();
        super.onDestroy();
    }

    // ------------------------------------------------------------------ driving

    private void send() {
        boolean pad = padForward != 0 || padLeft != 0;
        float scale = view.fast || padFast ? 1 : SLOW;
        view.shownForward = pad ? padForward : Protocol.axis(view.forward);
        view.shownLeft = pad ? padLeft : Protocol.axis(view.left);
        if (link == null || openedAt == 0) return;
        if (stopsLeft > 0) {
            stopsLeft--;
            link.urgent(Protocol.STOP);
        }
        link.drive(Protocol.drive(view.shownForward * scale, view.shownLeft * scale));
    }

    private boolean fresh() { return status != null && SystemClock.elapsedRealtime() - statusAt < 2500; }

    private void show() {
        boolean open = link != null && openedAt != 0;
        view.connected = open;
        view.connecting = link != null && !open;
        view.gamepad = padId >= 0;
        view.running = open && fresh() && status.state >= Protocol.ARMING;
        view.canGo = open && fresh() && status.state == Protocol.IDLE;
        if (open) {
            if (fresh()) {
                view.title = status.text();
                view.detail = String.format(Locale.US, "Battery %.1f V   Lean %d\u00b0", status.battery, status.tiltDeg);
            } else {
                view.title = "Connected";
                view.detail = SystemClock.elapsedRealtime() - openedAt < 3000 ? "Waiting for the robot" : "The robot is not answering. Is phone control on?";
            }
        }
        view.invalidate();
    }

    @Override public void go() {
        if (link == null || !view.canGo) return;
        stopsLeft = 0;
        link.urgent(Protocol.GO);
    }

    @Override public void stop() {
        if (link != null) link.urgent(Protocol.STOP);
        stopsLeft = 3; // repeated, in case one is lost on the way
    }

    @Override public void toggleSpeed() { view.fast = !view.fast; }

    // ------------------------------------------------------------------ game controller

    private static boolean isPad(InputDevice d) {
        return d != null && !d.isVirtual() && (d.getSources() & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK;
    }

    @Override public boolean dispatchGenericMotionEvent(MotionEvent e) {
        if (!e.isFromSource(InputDevice.SOURCE_JOYSTICK) || e.getAction() != MotionEvent.ACTION_MOVE) return super.dispatchGenericMotionEvent(e);
        padId = e.getDeviceId();
        float hatX = e.getAxisValue(MotionEvent.AXIS_HAT_X), hatY = e.getAxisValue(MotionEvent.AXIS_HAT_Y);
        padForward = -(hatY != 0 ? hatY : Protocol.axis(e.getAxisValue(MotionEvent.AXIS_Y)));
        padLeft = -(hatX != 0 ? hatX : Protocol.axis(e.getAxisValue(MotionEvent.AXIS_Z)));
        return true;
    }

    /** OPTIONS starts, SHARE stops, R1 held is fast. */
    @Override public boolean dispatchKeyEvent(KeyEvent e) {
        if (!KeyEvent.isGamepadButton(e.getKeyCode())) return super.dispatchKeyEvent(e);
        padId = e.getDeviceId();
        boolean down = e.getAction() == KeyEvent.ACTION_DOWN;
        if (e.getKeyCode() == KeyEvent.KEYCODE_BUTTON_R1) padFast = down;
        if (down && e.getRepeatCount() == 0) {
            if (e.getKeyCode() == KeyEvent.KEYCODE_BUTTON_START) go();
            if (e.getKeyCode() == KeyEvent.KEYCODE_BUTTON_SELECT) stop();
        }
        return true; // otherwise Android turns some buttons into Back
    }

    @Override public void onInputDeviceAdded(int id) {
        if (isPad(InputDevice.getDevice(id))) padId = id;
    }

    @Override public void onInputDeviceChanged(int id) {}

    /** A controller that switches off must not leave its last stick position behind. */
    @Override public void onInputDeviceRemoved(int id) {
        if (id != padId) return;
        padId = -1;
        padForward = padLeft = 0;
        padFast = false;
    }

    // ------------------------------------------------------------------ connecting

    @Override public void connect() {
        if (link != null) {
            link.close();
            onClosed("Tap Connect");
            return;
        }
        if (!ready()) return;
        String last = prefs.getString("address", null);
        if (last == null) {
            chooseRobot();
            return;
        }
        fromMemory = true;
        open(bluetooth.getRemoteDevice(last), prefs.getBoolean("classic", false));
    }

    private String[] permissions() {
        return Build.VERSION.SDK_INT >= 31 ? new String[] {Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT}
                : new String[] {Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.ACCESS_FINE_LOCATION};
    }

    private boolean allowed() {
        for (String p : permissions()) if (checkSelfPermission(p) != PackageManager.PERMISSION_GRANTED) return false;
        return true;
    }

    private boolean ready() {
        if (bluetooth == null) {
            onClosed("This device has no Bluetooth");
            return false;
        }
        if (!allowed()) {
            requestPermissions(permissions(), 1);
            return false;
        }
        if (!bluetooth.isEnabled()) {
            startActivity(new Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE));
            return false;
        }
        return true;
    }

    @Override public void onRequestPermissionsResult(int code, String[] names, int[] results) {
        if (allowed()) connect();
        else onClosed("Allow Nearby devices for this app in Android's settings");
    }

    /** Shows what is in range. Holding Connect also gets here. */
    @Override public void chooseRobot() {
        if (link != null || !ready()) return;
        List<BluetoothDevice> devices = new ArrayList<>();
        List<Boolean> classic = new ArrayList<>();
        ArrayAdapter<String> names = new ArrayAdapter<>(this, android.R.layout.simple_list_item_1);
        for (BluetoothDevice d : bluetooth.getBondedDevices()) {
            if (d.getType() != BluetoothDevice.DEVICE_TYPE_CLASSIC) continue;
            devices.add(d);
            classic.add(true);
            names.add(d.getName() + "  (paired)");
        }
        BluetoothLeScanner scanner = bluetooth.getBluetoothLeScanner();
        ScanCallback found = new ScanCallback() {
            @Override public void onScanResult(int type, ScanResult r) {
                String name = r.getScanRecord() == null ? null : r.getScanRecord().getDeviceName();
                if (name == null) name = r.getDevice().getName();
                int i = devices.indexOf(r.getDevice());
                if (i < 0) {
                    devices.add(r.getDevice());
                    classic.add(false);
                    names.add((name == null ? "No name" : name) + "  " + r.getDevice().getAddress());
                } else if (name != null && names.getItem(i) != null && names.getItem(i).startsWith("No name")) {
                    names.remove(names.getItem(i));
                    names.insert(name + "  " + r.getDevice().getAddress(), i);
                }
            }
        };
        if (scanner != null) scanner.startScan(found);
        new AlertDialog.Builder(this).setTitle("Which one is the robot?")
                .setAdapter(names, (dialog, i) -> {
                    fromMemory = false;
                    open(devices.get(i), classic.get(i));
                })
                .setNegativeButton("Cancel", null)
                .setOnDismissListener(d -> {
                    if (scanner != null && bluetooth.isEnabled()) scanner.stopScan(found);
                }).show();
    }

    private void open(BluetoothDevice d, boolean classic) {
        prefs.edit().putString("address", d.getAddress()).putBoolean("classic", classic).apply();
        openedAt = 0;
        status = null;
        view.title = "Connecting";
        view.detail = "";
        link = classic ? new ClassicLink(d, this) : new BleLink(this, d, this);
    }

    @Override public void onOpen() { openedAt = SystemClock.elapsedRealtime(); }

    @Override public void onStatus(Protocol.Status s) {
        status = s;
        statusAt = SystemClock.elapsedRealtime();
    }

    @Override public void onClosed(String why) {
        boolean list = fromMemory && link != null && openedAt == 0 && !"Tap Connect".equals(why);
        link = null;
        openedAt = 0;
        status = null;
        stopsLeft = 0;
        fromMemory = false;
        view.title = "Not connected";
        view.detail = why;
        if (list && !isFinishing()) chooseRobot();
    }
}
