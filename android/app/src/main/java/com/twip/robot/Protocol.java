package com.twip.robot;

/** The text lines exchanged with the robot. See firmware/yahboom/target/phone.h. */
final class Protocol {
    static final String GO = "GO\n", STOP = "STOP\n";
    static final int IDLE = 1, ARMING = 2, ARMED = 3;

    private static final String[] STATES = {"Starting up", "Ready", "Getting up", "Balancing", "Motor test", "Motor test"};
    private static final String[] STOPS = {"", "", "It leaned too far", "It went too fast", "It rolled too far",
            "Battery is low", "Tilt sensor problem", "Program ran late", ""};

    private Protocol() {}

    /** Forward and left turn, -1 to 1. */
    static String drive(float forward, float left) {
        return "D" + percent(forward) + "," + percent(left) + "\n";
    }

    private static int percent(float x) {
        return Math.round(100 * Math.max(-1, Math.min(1, x)));
    }

    /** -1 to 1 with a dead band around the center. */
    static float axis(float x) {
        float a = Math.min(1, (Math.abs(x) - 0.12f) / 0.88f);
        return a <= 0 ? 0 : Math.signum(x) * a;
    }

    static final class Status {
        int state, stop, tiltDeg, positionCm;
        float battery;

        String text() {
            String s = state < STATES.length ? STATES[state] : "?";
            return state == IDLE && stop < STOPS.length && !STOPS[stop].isEmpty() ? s + ": " + STOPS[stop] : s;
        }
    }

    /** A status line without its line end, or null if it is something else. */
    static Status parse(String line) {
        if (!line.startsWith("T")) return null;
        String[] f = line.substring(1).split(",", -1);
        if (f.length != 5) return null;
        try {
            Status s = new Status();
            s.state = Integer.parseInt(f[0]);
            s.stop = Integer.parseInt(f[1]);
            s.battery = Integer.parseInt(f[2]) / 10f;
            s.tiltDeg = Integer.parseInt(f[3]);
            s.positionCm = Integer.parseInt(f[4]);
            return s.state < 0 || s.stop < 0 ? null : s;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** Collects received bytes into lines. */
    static final class Lines {
        private final StringBuilder buf = new StringBuilder();

        /** Returns the last status in the data, or null. */
        Status add(byte[] data, int n) {
            Status last = null;
            for (int i = 0; i < n; i++) {
                char c = (char) (data[i] & 0xFF);
                if (c == '\n' || c == '\r') {
                    Status s = parse(buf.toString());
                    if (s != null) last = s;
                    buf.setLength(0);
                } else if (buf.length() < 64) {
                    buf.append(c);
                }
            }
            return last;
        }
    }
}
