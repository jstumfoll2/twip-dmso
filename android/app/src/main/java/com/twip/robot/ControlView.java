package com.twip.robot;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.MotionEvent;
import android.view.View;

/** The whole screen: a drive stick, a steering stick, GO, STOP, speed and connection. */
@SuppressLint("ViewConstructor")
final class ControlView extends View {
    interface Actions {
        void go();

        void stop();

        void connect();

        void chooseRobot();

        void toggleSpeed();
    }

    private static final int BG = Color.rgb(15, 23, 42), PANEL = Color.rgb(30, 41, 59), LINE = Color.rgb(71, 85, 105);
    private static final int TEXT = Color.WHITE, DIM = Color.rgb(148, 163, 184);
    private static final int GREEN = Color.rgb(22, 163, 74), RED = Color.rgb(220, 38, 38), BLUE = Color.rgb(37, 99, 235), AMBER = Color.rgb(217, 119, 6);

    private final Actions actions;
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF go = new RectF(), stop = new RectF(), speed = new RectF(), connect = new RectF();
    private float driveX, turnX, stickY, reach, unit;
    private int drivePointer = -1, turnPointer = -1;
    private long connectDown;

    /** Touch, -1 to 1: forward, and turn to the left. */
    float forward, left;
    /** What is being sent, from touch or the game controller; moves the knobs. */
    float shownForward, shownLeft;
    boolean connected, connecting, canGo, running, fast, gamepad;
    String title = "Not connected", detail = "Tap Connect";

    ControlView(Context context, Actions actions) {
        super(context);
        this.actions = actions;
        setBackgroundColor(BG);
    }

    @Override protected void onSizeChanged(int w, int h, int ow, int oh) {
        unit = Math.min(h / 100f, w / 190f);
        reach = 21 * unit;
        stickY = h * 0.6f;
        driveX = 34 * unit + w * 0.01f;
        turnX = w - driveX;
        float cx = w / 2f, half = Math.min(26 * unit, (turnX - driveX) / 2 - reach - 13 * unit);
        go.set(cx - half, h * 0.32f, cx + half, h * 0.53f);
        stop.set(cx - half, h * 0.57f, cx + half, h * 0.78f);
        speed.set(cx - half, h * 0.82f, cx + half, h * 0.94f);
        connect.set(w - 42 * unit, 4 * unit, w - 5 * unit, 18 * unit);
    }

    @Override protected void onDraw(Canvas c) {
        text(c, title, 6 * unit, 11 * unit, 8, TEXT, Paint.Align.LEFT);
        text(c, detail, 6 * unit, 19 * unit, 5, DIM, Paint.Align.LEFT);
        button(c, connect, connecting ? "Connecting" : connected ? "Disconnect" : "Connect", connected || connecting ? PANEL : BLUE, 5.5f, true);
        button(c, go, "GO", GREEN, 11, canGo);
        button(c, stop, "STOP", RED, 11, running);
        button(c, speed, fast ? "Fast" : "Slow", fast ? AMBER : PANEL, 6, true);
        stick(c, driveX, 0, -shownForward, "DRIVE", true);
        stick(c, turnX, -shownLeft, 0, "TURN", false);
        if (gamepad) text(c, "Game controller on", getWidth() / 2f, 27 * unit, 5, DIM, Paint.Align.CENTER);
    }

    private void stick(Canvas c, float cx, float dx, float dy, String label, boolean vertical) {
        float r = 13 * unit, w = vertical ? r + 2 * unit : r + 2 * unit + reach, h = vertical ? r + 2 * unit + reach : r + 2 * unit;
        paint.setColor(PANEL);
        c.drawRoundRect(cx - w, stickY - h, cx + w, stickY + h, r + 2 * unit, r + 2 * unit, paint);
        paint.setColor(LINE);
        for (int s = -1; s <= 1; s += 2) { // arrows
            float ax = vertical ? 0 : s * (reach + 6 * unit), ay = vertical ? s * (reach + 6 * unit) : 0, k = 4 * unit;
            android.graphics.Path p = new android.graphics.Path();
            p.moveTo(cx + ax + (vertical ? 0 : s * k), stickY + ay + (vertical ? s * k : 0));
            p.lineTo(cx + ax + (vertical ? -k : 0), stickY + ay + (vertical ? 0 : -k));
            p.lineTo(cx + ax + (vertical ? k : 0), stickY + ay + (vertical ? 0 : k));
            p.close();
            c.drawPath(p, paint);
        }
        paint.setColor(running ? BLUE : LINE);
        float x = cx + dx * reach, y = stickY + dy * reach;
        c.drawCircle(x, y, r, paint);
        text(c, label, x, y + 1.7f * unit, 5, TEXT, Paint.Align.CENTER);
    }

    private void button(Canvas c, RectF r, String s, int color, float size, boolean on) {
        paint.setColor(on ? color : PANEL);
        c.drawRoundRect(r, 5 * unit, 5 * unit, paint);
        text(c, s, r.centerX(), r.centerY() + size * unit * 0.36f, size, on ? TEXT : DIM, Paint.Align.CENTER);
    }

    private void text(Canvas c, String s, float x, float y, float size, int color, Paint.Align align) {
        paint.setColor(color);
        paint.setTextSize(size * unit);
        paint.setTextAlign(align);
        paint.setTypeface(size > 6 ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
        c.drawText(s, x, y, paint);
    }

    @SuppressLint("ClickableViewAccessibility")
    @Override public boolean onTouchEvent(MotionEvent e) {
        int i = e.getActionIndex(), id = e.getPointerId(i);
        float x = e.getX(i), y = e.getY(i);
        switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
            case MotionEvent.ACTION_POINTER_DOWN:
                // STOP works even when the screen thinks the motors are off.
                if (stop.contains(x, y)) actions.stop();
                else if (go.contains(x, y)) actions.go();
                else if (speed.contains(x, y)) actions.toggleSpeed();
                else if (connect.contains(x, y)) connectDown = e.getEventTime();
                else if (y > 25 * unit && x < go.left && drivePointer < 0) drivePointer = id;
                else if (y > 25 * unit && x > go.right && turnPointer < 0) turnPointer = id;
                break;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_POINTER_UP:
                if (connectDown != 0 && connect.contains(x, y)) {
                    if (e.getEventTime() - connectDown > 600) actions.chooseRobot();
                    else actions.connect();
                }
                if (id == drivePointer) drivePointer = -1;
                if (id == turnPointer) turnPointer = -1;
                connectDown = 0;
                break;
            case MotionEvent.ACTION_CANCEL:
                release();
                return true;
            default:
        }
        forward = left = 0;
        for (int k = 0; k < e.getPointerCount(); k++) {
            if (e.getPointerId(k) == drivePointer) forward = limit((stickY - e.getY(k)) / reach);
            if (e.getPointerId(k) == turnPointer) left = limit((turnX - e.getX(k)) / reach);
        }
        invalidate();
        return true;
    }

    void release() {
        drivePointer = turnPointer = -1;
        forward = left = 0;
        invalidate();
    }

    private static float limit(float v) { return Math.max(-1, Math.min(1, v)); }
}
