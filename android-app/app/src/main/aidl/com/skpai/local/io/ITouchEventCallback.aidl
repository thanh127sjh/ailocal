package com.skpai.local.io;

oneway interface ITouchEventCallback {
    void onTouchSlotEvent(long timestampMs, int slot, int trackingId, int rawX, int rawY, boolean down);
    void onHardwareKey(int keyCode, boolean down, long timestampMs);
}
