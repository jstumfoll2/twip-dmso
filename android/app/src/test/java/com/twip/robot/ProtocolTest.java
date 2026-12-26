package com.twip.robot;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import org.junit.Test;

public class ProtocolTest {
    @Test public void driveIsPercentAndLimited() {
        assertEquals("D50,-100\n", Protocol.drive(0.5f, -1.7f));
        assertEquals("D0,0\n", Protocol.drive(0, 0));
        assertEquals(true, Protocol.drive(-1, -1).length() <= 20); // one Bluetooth LE packet
    }

    @Test public void smallStickOffsetsAreZero() {
        assertEquals(0, Protocol.axis(-0.1f), 0);
        assertEquals(1, Protocol.axis(1), 1e-6);
        assertEquals(-1, Protocol.axis(-1), 1e-6);
    }

    @Test public void statusArrivesInPieces() {
        Protocol.Lines l = new Protocol.Lines();
        assertNull(l.add("OK+CONN\r\nT3,0,1".getBytes(), 15));
        Protocol.Status s = l.add("24,-2,35\n".getBytes(), 9);
        assertEquals(3, s.state);
        assertEquals(12.4f, s.battery, 1e-6);
        assertEquals(-2, s.tiltDeg);
        assertEquals("Balancing", s.text());
    }

    @Test public void badStatusIsIgnored() {
        for (String t : new String[] {"", "T", "T1,2,3", "T1,2,3,4,x", "D1,2,3,4,5", "T-1,0,0,0,0"}) assertNull(Protocol.parse(t));
        assertEquals("Ready: It leaned too far", Protocol.parse("T1,2,120,0,0").text());
    }

    @Test public void onlyTheNewestDriveIsKeptAndStopGoesFirst() {
        Outbox o = new Outbox();
        o.drive("D1,0\n");
        o.drive("D2,0\n");
        o.urgent(Protocol.GO);
        o.urgent(Protocol.STOP);
        assertEquals(Protocol.STOP, o.poll());
        assertEquals("D2,0\n", o.poll());
        assertNull(o.poll());
    }
}
