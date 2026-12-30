package com.skpai.local.io;

import com.skpai.local.io.ITouchEventCallback;

interface ISkpShizukuService {
    void destroy() = 16777114;

    boolean isAlive();
    boolean injectMultiTouch(in int[] pointerIds, in float[] xs, in float[] ys, int action, long downTime);
    void releaseAllPointers();

    boolean startInputListeners(String touchDevPath, String volDownDevPath, String volUpDevPath, ITouchEventCallback cb);
    void stopInputListeners();

    int getHardwareBrightness();
    boolean setHardwareBrightness(int level);
    String getForegroundPackage();
    boolean launchComponent(String componentName);
    boolean forceStopPackage(String packageName);
}
