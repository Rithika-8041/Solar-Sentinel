import { OrbitControls, RoundedBox } from "@react-three/drei"
import { Canvas, useFrame, useThree } from "@react-three/fiber"
import { Component, type ReactNode, useEffect, useMemo, useRef } from "react"
import * as THREE from "three"

export interface SolarSceneProps {
  /** Sine of the sun's angle: 1 overhead, 0 at the horizon. */
  sunHeight: number
  /** -1 at sunrise, 0 at midday, 1 at sunset. */
  sunTravel: number
  /** 0 clear, 1 fully overcast. */
  cloud: number
  /** Share of rated power being made, 0 to 1. */
  output: number
  /** How many of the 8 panels to show as working. */
  working: number
  className?: string
}

const still = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
const coarse = typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches
const ease = (from: number, to: number, delta: number) => (still ? to : THREE.MathUtils.damp(from, to, 4, delta))

const SLOPE = 0.5
const WORKING = new THREE.Color("#1d55b5")
const IDLE = new THREE.Color("#8b8f96")

/** Solar cells drawn once and shared by every panel. */
function useCellTexture() {
  return useMemo(() => {
    const canvas = document.createElement("canvas")
    canvas.width = 192
    canvas.height = 256
    const c = canvas.getContext("2d")!
    c.fillStyle = "#ffffff"
    c.fillRect(0, 0, 192, 256)
    c.fillStyle = "#b9c6dd"
    for (let x = 0; x < 3; x++) {
      for (let y = 0; y < 4; y++) c.fillRect(x * 64 + 3, y * 64 + 3, 58, 58)
    }
    c.strokeStyle = "rgba(255,255,255,.55)"
    c.lineWidth = 1.5
    for (let x = 16; x < 192; x += 16) {
      c.beginPath()
      c.moveTo(x, 0)
      c.lineTo(x, 256)
      c.stroke()
    }
    const texture = new THREE.CanvasTexture(canvas)
    texture.colorSpace = THREE.SRGBColorSpace
    texture.anisotropy = 8
    return texture
  }, [])
}

function Panel({ x, y, on }: { x: number; y: number; on: boolean }) {
  const texture = useCellTexture()
  const face = useRef<THREE.MeshStandardMaterial>(null)
  useFrame((_, delta) => {
    if (!face.current) return
    face.current.color.lerp(on ? WORKING : IDLE, still ? 1 : 1 - Math.exp(-5 * delta))
    face.current.metalness = ease(face.current.metalness, on ? 0.35 : 0, delta)
    face.current.roughness = ease(face.current.roughness, on ? 0.25 : 0.95, delta)
  })
  return (
    <group position={[x, y, 0.07]}>
      <mesh castShadow>
        <boxGeometry args={[0.86, 0.94, 0.05]} />
        <meshStandardMaterial color="#e7ecf2" metalness={0.5} roughness={0.4} />
      </mesh>
      <mesh position={[0, 0, 0.028]}>
        <planeGeometry args={[0.8, 0.88]} />
        <meshStandardMaterial ref={face} map={texture} color="#1d55b5" roughness={0.25} metalness={0.35} />
      </mesh>
    </group>
  )
}

/** Dots of energy running down the wall from the panels to the inverter. More power means more dots. */
function Energy({ output }: { output: number }) {
  const group = useRef<THREE.Group>(null)
  const path = useMemo(() => new THREE.CatmullRomCurve3([
    new THREE.Vector3(1.9, 1.58, 0.75), new THREE.Vector3(1.9, 1.2, 0.75),
    new THREE.Vector3(1.9, 0.9, 0.75), new THREE.Vector3(1.9, 0.62, 0.75)]), [])
  const count = Math.round(output * 10)
  const travelled = useRef(0)
  useFrame((_, delta) => {
    travelled.current += delta * 0.22
    group.current?.children.forEach((dot, i) => {
      const along = still ? i / 10 : (travelled.current + i / 10) % 1
      dot.position.copy(path.getPointAt(along))
      dot.visible = i < count
    })
  })
  return (
    <>
      <mesh>
        <tubeGeometry args={[path, 40, 0.025, 8]} />
        <meshStandardMaterial color="#53647a" />
      </mesh>
      {/* The inverter, on the side wall. */}
      <RoundedBox args={[0.16, 0.5, 0.4]} radius={0.04} position={[1.92, 0.5, 0.75]} castShadow>
        <meshStandardMaterial color="#e9edf2" roughness={0.6} />
      </RoundedBox>
      <group ref={group}>
        {Array.from({ length: 10 }, (_, i) => (
          <mesh key={i}>
            <sphereGeometry args={[0.065, 16, 16]} />
            <meshBasicMaterial color="#ffc533" toneMapped={false} />
          </mesh>
        ))}
      </group>
    </>
  )
}

function House({ output, working }: { output: number; working: number }) {
  const windows = useRef<THREE.MeshStandardMaterial[]>([])
  useFrame((_, delta) => {
    windows.current.forEach((m) => { m.emissiveIntensity = ease(m.emissiveIntensity, 0.1 + output * 1.6, delta) })
  })
  const gable = useMemo(() => {
    const shape = new THREE.Shape([new THREE.Vector2(-1.3, 0), new THREE.Vector2(1.3, 0), new THREE.Vector2(0, 0.71)])
    return new THREE.ExtrudeGeometry(shape, { depth: 3.7, bevelEnabled: false })
  }, [])
  return (
    <group>
      <mesh position={[0, 0.65, 0]} castShadow receiveShadow>
        <boxGeometry args={[3.7, 1.3, 2.6]} />
        <meshStandardMaterial color="#fbf6ea" roughness={0.9} />
      </mesh>
      <mesh geometry={gable} position={[1.85, 1.3, 0]} rotation={[0, -Math.PI / 2, 0]} castShadow>
        <meshStandardMaterial color="#fbf6ea" roughness={0.9} />
      </mesh>
      {/* The sunny side of the roof, with eight panels. */}
      <group position={[0, 1.63, 0.9]} rotation={[-Math.PI / 2 + SLOPE, 0, 0]}>
        <mesh castShadow receiveShadow>
          <boxGeometry args={[4.1, 2.05, 0.08]} />
          <meshStandardMaterial color="#b9553a" roughness={0.9} />
        </mesh>
        {Array.from({ length: 8 }, (_, i) => (
          <Panel key={i} x={(i % 4) * 0.93 - 1.395} y={0.5 - Math.floor(i / 4)} on={i < working} />
        ))}
      </group>
      <mesh position={[0, 1.63, -0.9]} rotation={[Math.PI / 2 - SLOPE, 0, 0]} castShadow>
        <boxGeometry args={[4.1, 2.05, 0.08]} />
        <meshStandardMaterial color="#b9553a" roughness={0.9} />
      </mesh>
      <mesh position={[-0.05, 0.45, 1.31]}>
        <boxGeometry args={[0.56, 0.9, 0.04]} />
        <meshStandardMaterial color="#1f6f78" roughness={0.7} />
      </mesh>
      {[-1.15, 1.05].map((x, i) => (
        <RoundedBox key={x} args={[0.72, 0.56, 0.05]} radius={0.03} position={[x, 0.68, 1.31]}>
          <meshStandardMaterial ref={(m) => { if (m) windows.current[i] = m }} color="#8a7a4d"
            emissive="#ffb92e" emissiveIntensity={0.2} />
        </RoundedBox>
      ))}
      <Energy output={output} />
    </group>
  )
}

function Sky({ sunHeight, sunTravel, cloud }: Pick<SolarSceneProps, "sunHeight" | "sunTravel" | "cloud">) {
  const sun = useRef<THREE.Group>(null)
  const light = useRef<THREE.DirectionalLight>(null)
  const fill = useRef<THREE.HemisphereLight>(null)
  const clouds = useRef<THREE.Group>(null)
  const halo = useMemo(() => {
    const canvas = document.createElement("canvas")
    canvas.width = canvas.height = 128
    const c = canvas.getContext("2d")!
    const glow = c.createRadialGradient(64, 64, 10, 64, 64, 64)
    glow.addColorStop(0, "rgba(255,225,130,.95)")
    glow.addColorStop(1, "rgba(255,225,130,0)")
    c.fillStyle = glow
    c.fillRect(0, 0, 128, 128)
    return new THREE.CanvasTexture(canvas)
  }, [])
  const up = Math.max(sunHeight, 0)
  const target = new THREE.Vector3(sunTravel * 3.6, -0.6 + up * 4.9, -3.5)
  const day = THREE.MathUtils.smoothstep(sunHeight, -0.05, 0.35)

  useFrame((_, delta) => {
    const step = still ? 1 : 1 - Math.exp(-4 * delta)
    sun.current?.position.lerp(target, step)
    if (light.current) {
      light.current.position.lerp(new THREE.Vector3(sunTravel * 6, 2 + up * 7, 6), step)
      light.current.intensity = ease(light.current.intensity, day * (3.4 - cloud * 2.6), delta)
    }
    if (fill.current) fill.current.intensity = ease(fill.current.intensity, 0.5 + day * 1.5, delta)
    clouds.current?.children.forEach((group, i) => {
      const size = cloud > 0.12 ? (0.55 + cloud * 0.6) : 0.0001
      group.scale.setScalar(ease(group.scale.x, size, delta))
      if (!still) group.position.x += delta * 0.06 * (i % 2 ? 1 : 0.7)
      if (group.position.x > 5) group.position.x = -5
    })
  })
  return (
    <>
      <hemisphereLight ref={fill} args={["#e3f1ff", "#7c9a63", 1.5]} />
      <directionalLight ref={light} position={[0, 7, 6]} intensity={2.5} castShadow
        shadow-mapSize={[1024, 1024]} shadow-camera-left={-5} shadow-camera-right={5}
        shadow-camera-top={5} shadow-camera-bottom={-5} shadow-bias={-0.0005} />
      <group ref={sun} position={target}>
        <mesh>
          <sphereGeometry args={[0.46, 32, 32]} />
          <meshBasicMaterial color="#ffd04d" toneMapped={false} />
        </mesh>
        <sprite scale={[3.2 - cloud * 1.6, 3.2 - cloud * 1.6, 1]}>
          <spriteMaterial map={halo} transparent depthWrite={false} toneMapped={false} />
        </sprite>
      </group>
      <group ref={clouds}>
        {[[-2.6, 3.6, -2.6], [0.6, 4.1, -2.9], [2.9, 3.4, -2.4], [-0.8, 3.1, -2.2]].map(([x, y, z], i) => (
          <group key={i} position={[x, y, z]} scale={0.0001}>
            {[[0, 0, 0.55], [0.55, -0.08, 0.42], [-0.55, -0.1, 0.4], [0.15, 0.28, 0.4]].map(([a, b, r], n) => (
              <mesh key={n} position={[a, b, 0]}>
                <sphereGeometry args={[r, 20, 20]} />
                <meshStandardMaterial color="#f4f7fb" roughness={1} />
              </mesh>
            ))}
          </group>
        ))}
      </group>
    </>
  )
}

/** If 3D graphics are unavailable, the rest of the page must still work. */
class Guard extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? null : this.props.children
  }
}

export function SolarScene({ className, ...scene }: SolarSceneProps) {
  return (
    <div className={className} aria-hidden="true">
      <Guard>
        <Canvas shadows="percentage" dpr={[1, 2]} camera={{ position: [4.3, 4.3, 11.6], fov: 38 }}
          gl={{ alpha: true, antialias: true }} style={{ touchAction: "pan-y" }}>
          <Sky sunHeight={scene.sunHeight} sunTravel={scene.sunTravel} cloud={scene.cloud} />
          <House output={scene.output} working={scene.working} />
          <mesh position={[0, -0.16, 0]} receiveShadow>
            <cylinderGeometry args={[4, 3.7, 0.3, 64]} />
            <meshStandardMaterial color="#86b35c" roughness={1} />
          </mesh>
          {[[-3, 0, -0.6, 1], [-2.75, 0, 1.2, 0.7], [3.1, 0, -1, 0.85]].map(([x, y, z, s]) => (
            <group key={x} position={[x, y, z]} scale={s}>
              <mesh position={[0, 0.3, 0]} castShadow>
                <cylinderGeometry args={[0.08, 0.1, 0.6, 10]} />
                <meshStandardMaterial color="#7a5a3c" />
              </mesh>
              <mesh position={[0, 1, 0]} castShadow>
                <icosahedronGeometry args={[0.58, 1]} />
                <meshStandardMaterial color="#4f8a48" roughness={1} flatShading />
              </mesh>
            </group>
          ))}
          {!coarse && (
            <OrbitControls target={[0, 1.35, 0]} enableZoom={false} enablePan={false}
              minPolarAngle={0.9} maxPolarAngle={1.45} minAzimuthAngle={-0.7} maxAzimuthAngle={0.9} />
          )}
          {coarse && <LookAtHouse />}
          <MakeRoom />
        </Canvas>
      </Guard>
    </div>
  )
}

function LookAtHouse() {
  useFrame(({ camera }) => camera.lookAt(0, 1.35, 0))
  return null
}

/** On wide screens the form covers the left side, so slide the picture to the right of it. */
function MakeRoom() {
  const { camera, size } = useThree()
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return
    if (size.width >= 1024) {
      camera.setViewOffset(size.width, size.height, -272, 0, size.width, size.height)
      camera.zoom = Math.min(1, (size.width - 560) / (size.height * 0.96))   // shrink to fit narrow windows
    } else {
      camera.clearViewOffset()
      camera.zoom = 1.2
    }
    camera.updateProjectionMatrix()
  }, [camera, size])
  return null
}
