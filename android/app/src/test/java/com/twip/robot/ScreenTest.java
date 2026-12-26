package com.twip.robot;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;

import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.annotation.Config;
import org.robolectric.annotation.GraphicsMode;
import org.robolectric.util.ReflectionHelpers;

import java.io.File;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.List;

/** The screen and the game controller against a link that records what is sent. */
@RunWith(RobolectricTestRunner.class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = 34, qualifiers = "w800dp-h360dp-land-xhdpi")
public class ScreenTest {
    private final List<String> sent = new ArrayList<>();
    private MainActivity app;
    private ControlView view;

    @Before public void start() {
        app = Robolectric.buildActivity(MainActivity.class).setup().get();
        view = ReflectionHelpers.getField(app, "view");
        view.measure(View.MeasureSpec.makeMeasureSpec(1600, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(720, View.MeasureSpec.EXACTLY));
        view.layout(0, 0, 1600, 720);
        ReflectionHelpers.setField(app, "link", new Link() {
            @Override public void drive(String line) { sent.add(line); }

            @Override public void urgent(String line) { sent.add(line); }

            @Override public void close() {}
        });
        app.onOpen();
    }

    private void tick(String status) {
        app.onStatus(Protocol.parse(status));
        sent.clear();
        ReflectionHelpers.callInstanceMethod(app, "send");
        ReflectionHelpers.callInstanceMethod(app, "show");
    }

    private void touch(int action, float x, float y) {
        view.onTouchEvent(MotionEvent.obtain(0, 0, action, x, y, 0));
    }

    private void stick(float y, float z) {
        MotionEvent.PointerProperties p = new MotionEvent.PointerProperties();
        MotionEvent.PointerCoords c = new MotionEvent.PointerCoords();
        c.setAxisValue(MotionEvent.AXIS_Y, y);
        c.setAxisValue(MotionEvent.AXIS_Z, z);
        app.dispatchGenericMotionEvent(MotionEvent.obtain(0, 0, MotionEvent.ACTION_MOVE, 1, new MotionEvent.PointerProperties[] {p},
                new MotionEvent.PointerCoords[] {c}, 0, 0, 1, 1, 7, 0, InputDevice.SOURCE_JOYSTICK, 0));
    }

    private void save(String name) throws Exception {
        Bitmap b = Bitmap.createBitmap(1600, 720, Bitmap.Config.ARGB_8888);
        view.draw(new Canvas(b));
        File f = new File("build/screens/" + name + ".png");
        f.getParentFile().mkdirs();
        try (FileOutputStream o = new FileOutputStream(f)) {
            assertTrue(b.compress(Bitmap.CompressFormat.PNG, 100, o));
        }
    }

    @Test public void touchDrivesAndLettingGoStops() throws Exception {
        tick("T3,0,124,-1,0");
        touch(MotionEvent.ACTION_DOWN, 250, 100 + 332);
        touch(MotionEvent.ACTION_MOVE, 250, 0);
        tick("T3,0,124,-1,0");
        assertEquals(List.of("D40,0\n"), sent);
        save("driving");
        app.toggleSpeed();
        tick("T3,0,124,-1,0");
        assertEquals(List.of("D100,0\n"), sent);
        touch(MotionEvent.ACTION_UP, 250, 0);
        tick("T3,0,124,-1,0");
        assertEquals(List.of("D0,0\n"), sent);
    }

    @Test public void goOnlyWhenReadyStopAlways() throws Exception {
        tick("T3,0,124,0,0");
        app.go();
        assertEquals(List.of("D0,0\n"), sent);
        app.stop();
        assertEquals(Protocol.STOP, sent.get(1));
        for (int i = 0; i < 4; i++) tick("T1,1,124,-21,0");
        save("ready");
        app.go();
        assertEquals(List.of("D0,0\n", Protocol.GO), sent);
    }

    @Test public void gameController() {
        stick(-1, 0);
        tick("T3,0,124,0,0");
        assertEquals(List.of("D40,0\n"), sent);
        app.dispatchKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_BUTTON_R1));
        stick(0, 1);
        tick("T3,0,124,0,0");
        assertEquals(List.of("D0,-100\n"), sent); // stick right turns right
        ReflectionHelpers.setField(app, "padId", 7);
        app.onInputDeviceRemoved(7);
        tick("T3,0,124,0,0");
        assertEquals(List.of("D0,0\n"), sent);
        sent.clear();
        app.dispatchKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_BUTTON_SELECT));
        assertEquals(List.of(Protocol.STOP), sent);
    }
}
