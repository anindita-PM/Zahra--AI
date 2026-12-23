# Frontend 360° Avatar Viewer Lighting & Camera Contract

> **Architecture Goal:** Zero server-CPU rendering overhead. All `.glb` avatars exported by `multifitz_3d_worker` are standard glTF 2.0 binaries (`extensionsRequired: None`, embedded `KHR_lights_punctual` 3-point studio fallback) designed to render with studio-grade photorealism across web (`Three.js` / `React Three Fiber`, `<model-viewer>`) and mobile (`model_viewer_plus`).

---

## Fidelity and scan-fit data

The avatar contains a 2K colour atlas and lossless normal plus occlusion/roughness/metallic maps. Keep normal maps and mesh tangents when post-processing the GLB; stripping them makes close-up facial detail appear flat.

`anthropometry_report.mesh_fit` in the generation response compares requested dimensions with the final mesh (`final_measurement_delta_cm`). Use this as a fit-validation aid and surface any `input_limitations` (for example photo occlusion); a front photo alone cannot be presented as a perfect full-body scan.

---

## 1. Authoritative Viewer Calibration Parameters

| Parameter | Locked Value / Range | Rationale |
|---|---|---|
| **Environment IBL** | Studio Softbox 1K HDRI (`studio_softbox_1k.hdr`), `envMapIntensity: 0.9` | Soft wrap-around studio fill across Fitzpatrick I–VI skin tones and fabric weaves without blowing out highlights. |
| **Tone Mapping** | `AgX` (preferred) or `ACESFilmicToneMapping` | Natural highlight roll-off on fair skin (Fitzpatrick I–II) and rich melanin contrast without chalky grey washout (Fitzpatrick V–VI). |
| **Tone Mapping Exposure** | `1.05` | Calibrated against embedded 5200K key + 6500K fill studio lights and sRGB albedo textures. |
| **Camera FOV** | `38° – 42°` (recommended default `40°`) | Portrait telephoto focal equivalent (~50–60 mm), eliminating wide-angle limb/nose distortion. |
| **Orbit Target / Pivot** | `[0, 0.95, 0]` m (chest/waist midpoint; `0.55 * height_m`) | Keeps full-body 360° rotation centered cleanly; pinch/scroll zoom smoothly frames head-to-toe or denim hip/thigh fit. |
| **Camera Distance** | `2.6 m` (full body) / `1.4 m` (denim waist-to-ankle try-on) / `0.75 m` (face closeup) | Fits `1.52–1.94 m` avatars inside viewport with comfortable top/bottom margin. |
| **Floor Grounding & Contact Shadow** | `<ContactShadows position={[0, 0, 0]} opacity={0.42} scale={2.4} blur={2.2} far={1.2} />` | Worker grounds lowest footwear sole vertex strictly to `y = 0.000` (glTF Y-up). |
| **Embedded Lights Handling** | Keep `KHR_lights_punctual` lights enabled (`intensity` multiplier `1.0`) when no external directional rig is mounted; otherwise use HDRI (`0.9`) + subtle rim (`intensity: 0.65`) to avoid double-lighting. | Prevents over-exposure when combining HDRI IBL with embedded Blender lights. |
| **Alpha & Material Compliance** | `extensionsRequired: None`; opaque colour textures use JPEG while skin normal/ORM maps use lossless PNG; `MPFBHair` uses `alphaMode: "MASK"` + opaque inner scalp core; `MPFBEyelashes` uses `alphaMode: "BLEND"`. | Preserves close-up PBR detail and eliminates WebGL transparent depth-sorting glitches on 360° rotation. |

---

## 2. Reference Viewer Configurations

### A. Three.js / React Three Fiber (`@react-three/fiber` + `@react-three/drei`)

```tsx
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { Environment, OrbitControls, ContactShadows, useGLTF } from "@react-three/drei";

export function AvatarViewer({ glbUrl }: { glbUrl: string }) {
  const { scene } = useGLTF(glbUrl);

  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ fov: 40, position: [0, 1.05, 2.65], near: 0.05, far: 30 }}
      gl={{
        antialias: true,
        toneMapping: THREE.ACESFilmicToneMapping, // Use THREE.AgXToneMapping on Three >= r162
        toneMappingExposure: 1.05,
        outputColorSpace: THREE.SRGBColorSpace,
      }}
    >
      <color attach="background" args={["#F5F4F2"]} />
      <Environment files="/hdri/studio_softbox_1k.hdr" environmentIntensity={0.9} />
      <primitive object={scene} position={[0, 0, 0]} />
      <ContactShadows
        position={[0, 0, 0]}
        opacity={0.42}
        scale={2.4}
        blur={2.2}
        far={1.2}
        resolution={512}
      />
      <OrbitControls
        target={[0, 0.95, 0]}
        enablePan={false}
        minDistance={0.75}
        maxDistance={4.2}
        minPolarAngle={Math.PI * 0.18}
        maxPolarAngle={Math.PI * 0.54}
      />
    </Canvas>
  );
}
```

### B. Web `<model-viewer>` / Flutter `model_viewer_plus`

```html
<model-viewer
  src="/api/virtual-fit-preview/1"
  environment-image="/hdri/studio_softbox_1k.hdr"
  exposure="1.05"
  tone-mapping="agx"
  shadow-intensity="0.45"
  shadow-softness="0.85"
  field-of-view="40deg"
  camera-target="0m 0.95m 0m"
  camera-orbit="0deg 82deg 2.65m"
  min-camera-orbit="auto 35deg 0.8m"
  max-camera-orbit="auto 95deg 4.2m"
  camera-controls
  touch-action="pan-y"
  interaction-prompt="none"
></model-viewer>
```

---

## 3. glTF 2.0 Coordinate & Asset Guarantees

- **Up Axis & Scale:** Standard glTF `Y`-up, meters (`1 unit = 1 m`), avatar facing `+Z`, grounded at `y = 0.000 ± 0.005 m`.
- **Node & Mesh Naming Conventions:**
  - Body skin mesh: `MPFBHuman` / `Human`
  - Hair & inner scalp core: `MPFBHair` (`alphaMode: "MASK"`), `MPFBHairCore` (`alphaMode: "OPAQUE"`)
  - Optional occluded brows / lashes: `MPFBEyebrows`, `MPFBEyelashes` (`alphaMode: "BLEND"`)
  - Modular garments: `Garment_Top`, `Garment_Outerwear`, `Garment_Bottom`, `Garment_Dress`, `MPFBFootwear`, `Garment_Headwear`, `Garment_FacialHair`
- **No Mandatory Extensions:** `extensionsRequired` is strictly omitted (`None`) on every exported `.glb` so every browser, iOS WKWebView, and Android WebView loads the binary without Draco or WebP decoders.
