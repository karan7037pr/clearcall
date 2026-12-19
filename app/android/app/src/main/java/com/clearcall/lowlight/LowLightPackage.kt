package com.clearcall.lowlight

import com.facebook.react.ReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.uimanager.ViewManager
import com.oney.WebRTCModule.videoEffects.ProcessorProvider

class LowLightPackage : ReactPackage {
  override fun createNativeModules(reactContext: ReactApplicationContext): List<NativeModule> {
    LowLight.appContext = reactContext.applicationContext
    // Each call track._setVideoEffects(['enhance']) gets its own processor.
    ProcessorProvider.addProcessor(LowLight.EFFECT_NAME) { LowLightProcessor() }
    return listOf(LowLightModule(reactContext))
  }

  override fun createViewManagers(reactContext: ReactApplicationContext): List<ViewManager<*, *>> = emptyList()
}
