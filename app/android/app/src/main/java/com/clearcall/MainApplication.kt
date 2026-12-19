package com.clearcall

import android.app.Application
import com.facebook.react.PackageList
import com.facebook.react.ReactApplication
import com.facebook.react.ReactHost
import com.facebook.react.ReactNativeApplicationEntryPoint.loadReactNative
import com.facebook.react.defaults.DefaultReactHost.getDefaultReactHost
import com.clearcall.audio.NoiseCancelPackage
import com.clearcall.lowlight.LowLightPackage

class MainApplication : Application(), ReactApplication {

  override val reactHost: ReactHost by lazy {
    getDefaultReactHost(
      context = applicationContext,
      packageList =
        PackageList(this).packages.apply {
          // On-device low-light enhancement (TFLite) for outgoing video.
          add(LowLightPackage())
          add(NoiseCancelPackage())
        },
    )
  }

  override fun onCreate() {
    super.onCreate()
    loadReactNative(this)
    if (BuildConfig.DEBUG) com.clearcall.denoise.MicProbe.setDir(cacheDir)
  }
}
