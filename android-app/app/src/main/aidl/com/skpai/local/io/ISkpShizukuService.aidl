package com.skpai.local.io;

import com.skpai.local.io.ITouchEventCallback;

interface ISkpShizukuService {
    void destroy() = 16777114;

    boolean isAlive() = 1;
    boolean injectMultiTouch(in int[] pointerIds, in float[] xs, in float[] ys, int action, long downTime) = 2;
    void releaseAllPointers() = 3;

    boolean startInputListeners(String touchDevPath, String volDownDevPath, String volUpDevPath, ITouchEventCallback cb) = 4;
    void stopInputListeners() = 5;

    int getHardwareBrightness() = 6;
    boolean setHardwareBrightness(int level) = 7;
    String getForegroundPackage() = 8;
    boolean launchComponent(String componentName) = 9;
    boolean forceStopPackage(String packageName) = 10;
}
