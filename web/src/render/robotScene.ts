import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

/**
 * three.js view of the simulated robot.
 *
 * The renderer reads body transforms out of the simulation and does nothing
 * else: it owns no physics state and never writes back. That keeps the render
 * rate and the physics rate genuinely independent — a dropped frame changes
 * how often the robot is drawn, not how it moves.
 *
 * MuJoCo is Z-up and three.js is Y-up, so everything the simulation drives
 * lives under a root group rotated -90 degrees about X. Body transforms can
 * then be copied across unmodified.
 */

const MESH_URL = '/physics/h1.glb';

/** Node names in the glb are `<body>__geom<id>`; the prefix is the body. */
const NODE_SEPARATOR = '__';

export interface SceneTheme {
  background: string;
  floor: string;
  grid: string;
  robot: string;
  accent: string;
}

export const DARK_THEME: SceneTheme = {
  background: '#090b0e',
  floor: '#12161b',
  grid: '#262d36',
  robot: '#3b4551',
  accent: '#4ea8de',
};

export const LIGHT_THEME: SceneTheme = {
  background: '#e7e9ee',
  floor: '#dfe2e8',
  grid: '#c6ccd6',
  robot: '#a8b0bb',
  accent: '#1f7ae0',
};

export class RobotScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly root = new THREE.Group();
  private readonly bodyGroups = new Map<string, THREE.Group>();
  private readonly robotMaterial: THREE.MeshStandardMaterial;
  private readonly floor: THREE.Mesh;
  private readonly grid: THREE.GridHelper;
  private readonly resizeObserver: ResizeObserver;

  private disposed = false;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    theme: SceneTheme,
  ) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 60);
    this.camera.position.set(2.15, 1.25, 2.85);
    this.camera.lookAt(0, 0.88, 0);

    // MuJoCo Z-up to three.js Y-up.
    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);

    this.robotMaterial = new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.robot),
      roughness: 0.55,
      metalness: 0.35,
    });

    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(theme.floor), roughness: 0.95 }),
    );
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.receiveShadow = true;
    this.scene.add(this.floor);

    this.grid = new THREE.GridHelper(40, 80, theme.grid, theme.grid);
    this.grid.position.y = 0.002;
    const gridMaterial = this.grid.material as THREE.Material;
    gridMaterial.transparent = true;
    gridMaterial.opacity = 0.55;
    this.scene.add(this.grid);

    this.addLights();
    this.applyTheme(theme);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  /** Load the robot meshes and build one group per simulated body. */
  async loadRobot(bodyNames: readonly string[]): Promise<void> {
    const gltf = await new GLTFLoader().loadAsync(MESH_URL);

    for (const name of bodyNames) {
      const group = new THREE.Group();
      group.name = name;
      this.bodyGroups.set(name, group);
      this.root.add(group);
    }

    const meshes: THREE.Mesh[] = [];
    gltf.scene.traverse((object) => {
      if ((object as THREE.Mesh).isMesh) meshes.push(object as THREE.Mesh);
    });

    for (const mesh of meshes) {
      const bodyName = (mesh.name || mesh.parent?.name || '').split(NODE_SEPARATOR)[0];
      const group = bodyName ? this.bodyGroups.get(bodyName) : undefined;
      if (!group) continue;

      mesh.updateWorldMatrix(true, false);
      // The glb stores each geom in its body's frame; bake that into the mesh
      // so the group transform can be the body pose alone.
      const local = mesh.matrixWorld.clone();
      mesh.geometry.applyMatrix4(local);
      mesh.geometry.computeVertexNormals();
      mesh.position.set(0, 0, 0);
      mesh.quaternion.identity();
      mesh.scale.set(1, 1, 1);
      mesh.material = this.robotMaterial;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    }
  }

  /**
   * Copy body world transforms out of the simulation.
   *
   * @param xpos flat nbody*3 world positions
   * @param xquat flat nbody*4 world orientations, MuJoCo w,x,y,z order
   * @param bodies body name per index, as the simulation reports them
   */
  syncBodies(
    xpos: Float64Array,
    xquat: Float64Array,
    bodies: readonly { name: string; index: number }[],
  ): void {
    for (const body of bodies) {
      const group = this.bodyGroups.get(body.name);
      if (!group) continue;
      const p = body.index * 3;
      const q = body.index * 4;
      group.position.set(xpos[p]!, xpos[p + 1]!, xpos[p + 2]!);
      group.quaternion.set(xquat[q + 1]!, xquat[q + 2]!, xquat[q + 3]!, xquat[q]!);
    }
  }

  render(): void {
    if (this.disposed) return;
    this.renderer.render(this.scene, this.camera);
  }

  applyTheme(theme: SceneTheme): void {
    this.scene.background = new THREE.Color(theme.background);
    this.scene.fog = new THREE.Fog(theme.background, 8, 26);
    this.robotMaterial.color.set(theme.robot);
    (this.floor.material as THREE.MeshStandardMaterial).color.set(theme.floor);
    const gridMaterial = this.grid.material as THREE.Material & { color?: THREE.Color };
    gridMaterial.color?.set(theme.grid);
  }

  dispose(): void {
    this.disposed = true;
    this.resizeObserver.disconnect();
    this.renderer.dispose();
    this.scene.traverse((object) => {
      const mesh = object as THREE.Mesh;
      if (mesh.isMesh) mesh.geometry.dispose();
    });
    this.robotMaterial.dispose();
  }

  private addLights(): void {
    const hemi = new THREE.HemisphereLight(0xffffff, 0x20262e, 0.75);
    hemi.position.set(0, 6, 0);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 2.8);
    key.position.set(3.2, 5.4, 2.6);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 16;
    key.shadow.camera.left = -3;
    key.shadow.camera.right = 3;
    key.shadow.camera.top = 4;
    key.shadow.camera.bottom = -1;
    key.shadow.bias = -0.0008;
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xffffff, 0.55);
    fill.position.set(-3.5, 2.4, -2.2);
    this.scene.add(fill);

    // Rim light so the silhouette reads against a dark background.
    const rim = new THREE.DirectionalLight(0xbcd4e6, 0.9);
    rim.position.set(-1.6, 2.0, -3.4);
    this.scene.add(rim);
  }

  private resize(): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (width === 0 || height === 0) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }
}
