// One attended session. The web page cannot approve the system biometric prompt.
import Foundation
import LocalAuthentication

let context = LAContext()
context.localizedFallbackTitle = ""
context.touchIDAuthenticationAllowableReuseDuration = 0
guard context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: nil),
      context.biometryType == .touchID else { exit(2) }
if CommandLine.arguments.dropFirst() == ["--check"] { exit(0) }
guard CommandLine.arguments.count == 1 else { exit(2) }
context.evaluatePolicy(.deviceOwnerAuthenticationWithBiometrics,
    localizedReason: "Enable real OMX movement for 3 minutes. Confirm the arm is supported, the area is clear and the power switch is within reach.") { accepted, _ in
    exit(accepted ? 0 : 1)
}
dispatchMain()
