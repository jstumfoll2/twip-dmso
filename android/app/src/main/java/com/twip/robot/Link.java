package com.twip.robot;

/** A connection that carries text lines to the robot. */
interface Link {
    interface Listener {
        /** Called on the main thread. */
        void onOpen();

        void onStatus(Protocol.Status s);

        void onClosed(String why);
    }

    /** Replaces a drive command that has not left yet, so commands never pile up. */
    void drive(String line);

    /** GO and STOP: sent before anything else. */
    void urgent(String line);

    void close();
}
