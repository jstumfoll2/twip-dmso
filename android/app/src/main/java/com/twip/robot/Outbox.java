package com.twip.robot;

import java.util.ArrayDeque;

/** What still has to be sent: urgent lines in order, then only the newest drive command. */
final class Outbox {
    private final ArrayDeque<String> urgent = new ArrayDeque<>();
    private String drive;

    synchronized void drive(String line) {
        drive = line;
        notifyAll();
    }

    synchronized void urgent(String line) {
        if (line.equals(Protocol.STOP)) urgent.clear(); // a STOP cancels a GO that has not left yet
        urgent.add(line);
        notifyAll();
    }

    /** Next line, or null. */
    synchronized String poll() {
        if (!urgent.isEmpty()) return urgent.poll();
        String d = drive;
        drive = null;
        return d;
    }

    /** Next line, waiting for one. */
    synchronized String take() throws InterruptedException {
        for (;;) {
            String s = poll();
            if (s != null) return s;
            wait();
        }
    }
}
