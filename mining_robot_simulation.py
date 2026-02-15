
# mining_robot_simple_box.py - Simple blue box robot with X402 payment support
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import omni.replicator.core as rep
import omni
from omni.isaac.core import World
from pxr import UsdGeom, Gf, UsdLux
import numpy as np
from PIL import Image, ImageDraw
import base64
import io
import requests
import time
import os
import asyncio

# X402 Payment imports (optional - graceful fallback if not installed)
try:
    from x402.http.clients import x402HttpxClient
    from x402 import x402Client
    from x402.mechanisms.evm import EthAccountSigner
    from eth_account import Account
    PAYMENT_ENABLED = True
except ImportError:
    PAYMENT_ENABLED = False
    print("⚠️  X402 not installed - running without payment features")
    print("⚠️  Install with: pip install x402 eth-account")

print("🏗️  MINING ROBOT SIMULATION (WITH X402 PAYMENT)")
print("="*70)

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000/analyze")
ANALYSIS_INTERVAL = 40
ROBOT_SPEED = 0.15

# Payment Configuration (only if payment enabled)
if PAYMENT_ENABLED:
    ROBOT_PRIVATE_KEY = os.getenv("ROBOT_PRIVATE_KEY")
    if ROBOT_PRIVATE_KEY:
        try:
            account = Account.from_key(ROBOT_PRIVATE_KEY)
            signer = EthAccountSigner(account)
            payment_client = x402Client(signer=signer)
            print(f"✅ Robot Wallet Configured: {account.address}")
            print(f"⚠️  Ensure this wallet has Base Sepolia USDC!")
        except Exception as e:
            print(f"⚠️  Wallet configuration failed: {e}")
            PAYMENT_ENABLED = False
    else:
        print("⚠️  ROBOT_PRIVATE_KEY not set - payment disabled")
        PAYMENT_ENABLED = False

# Get stage
stage = omni.usd.get_context().get_stage()
world = World()

print("🏗️  Building mining tunnel...")


# ==================== HELPER ====================

def make_cube(path, position, scale, color):
    """Create a colored cube using direct USD API."""
    prim = UsdGeom.Cube.Define(stage, path)
    prim.AddTranslateOp().Set(Gf.Vec3f(*position))
    prim.AddScaleOp().Set(Gf.Vec3f(*scale) if isinstance(scale, (list, tuple)) else Gf.Vec3f(scale, scale, scale))
    prim.CreateDisplayColorAttr([color])
    return prim


def make_sphere(path, position, scale, color):
    """Create a colored sphere using direct USD API."""
    prim = UsdGeom.Sphere.Define(stage, path)
    prim.AddTranslateOp().Set(Gf.Vec3f(*position))
    s = scale if isinstance(scale, (list, tuple)) else (scale, scale, scale)
    prim.AddScaleOp().Set(Gf.Vec3f(*s))
    prim.CreateDisplayColorAttr([color])
    return prim


def make_cylinder(path, position, scale, color):
    """Create a colored cylinder using direct USD API."""
    prim = UsdGeom.Cylinder.Define(stage, path)
    prim.AddTranslateOp().Set(Gf.Vec3f(*position))
    s = scale if isinstance(scale, (list, tuple)) else (scale, scale, scale)
    prim.AddScaleOp().Set(Gf.Vec3f(*s))
    prim.CreateDisplayColorAttr([color])
    return prim


# ==================== ENVIRONMENT ====================

# Ground plane
print("   Creating ground...")
ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
ground.CreatePointsAttr([(-15, -15, 0), (15, -15, 0), (15, 15, 0), (-15, 15, 0)])
ground.CreateFaceVertexCountsAttr([4])
ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
ground.CreateExtentAttr([(-15, -15, 0), (15, 15, 0)])
ground.CreateDisplayColorAttr([(0.3, 0.25, 0.2)])

# Tunnel walls
print("   Creating tunnel walls...")
make_cube("/World/WallLeft", (-8, 0, 2), (0.5, 30, 4), (0.4, 0.35, 0.3))
make_cube("/World/WallRight", (8, 0, 2), (0.5, 30, 4), (0.45, 0.4, 0.35))

# Ceiling supports
for i, y in enumerate(range(-10, 15, 5)):
    make_cylinder(f"/World/Support_{i}", (0, y, 3.5), (0.15, 0.15, 0.5), (0.5, 0.5, 0.5))

# ==================== HAZARDS ====================
print("   Placing hazards...")

for i, pos in enumerate([(5, 3, 0.3), (5.5, 2.5, 0.5), (4.8, 3.5, 0.4)]):
    make_cube(f"/World/Rock_{i}", pos, 0.4, (0.7, 0.2, 0.1))

for i, pos in enumerate([(3, -2, 0.8), (7, 4, 0.8)]):
    make_cylinder(f"/World/Sensor_{i}", pos, (0.2, 0.2, 0.4), (0.9, 0.8, 0.0))

for i, pos in enumerate([(-5, 5, 0.2), (-5.5, 6, 0.3)]):
    make_sphere(f"/World/Debris_{i}", pos, 0.3, (0.3, 0.3, 0.3))

for i, pos in enumerate([(2, -5, 0.5), (-3, 7, 0.6)]):
    make_cube(f"/World/Equipment_{i}", pos, (0.6, 0.4, 0.5), (0.4, 0.5, 0.6))

# ==================== LIGHTING ====================
print("   Setting up lighting...")

dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
dome_light.CreateIntensityAttr(500)

dist_light = UsdLux.DistantLight.Define(stage, "/World/MainLight")
dist_light.CreateIntensityAttr(3000)

# ==================== SIMPLE BOX ROBOT ====================
print("   🤖 Building simple box robot...")

robot_base_y = -6

# Robot body (main blue box)
robot_body = make_cube("/World/Robot/Body", (0, robot_base_y, 0.5), (1.2, 0.8, 0.6), (0.2, 0.4, 0.7))
body_prim = robot_body.GetPrim()
body_xform = UsdGeom.Xformable(body_prim)

# Robot head (lighter blue)
make_cube("/World/Robot/Head", (0, robot_base_y, 1.0), (0.8, 0.6, 0.4), (0.3, 0.5, 0.8))

# Camera module (dark gray)
make_cube("/World/Robot/CamModule", (0.5, robot_base_y, 0.9), (0.3, 0.3, 0.3), (0.2, 0.2, 0.2))

# Wheels (4 black cylinders)
for i, pos in enumerate([
    (0.5, robot_base_y - 0.3, 0.15), (-0.5, robot_base_y - 0.3, 0.15),
    (0.5, robot_base_y + 0.3, 0.15), (-0.5, robot_base_y + 0.3, 0.15)
]):
    make_cylinder(f"/World/Robot/Wheel_{i}", pos, (0.15, 0.15, 0.25), (0.1, 0.1, 0.1))

# Robot arm (orange)
make_cylinder("/World/Robot/Arm", (0.3, robot_base_y, 0.5), (0.1, 0.1, 0.6), (0.8, 0.5, 0.2))

# Status light (green sphere on top)
status_sphere = make_sphere("/World/Robot/StatusLight", (0, robot_base_y, 1.3), 0.15, (0.2, 0.9, 0.2))
status_prim = status_sphere.GetPrim()

print("   ✅ Robot built!")

# ==================== CAMERA ====================
print("   Installing camera system...")

robot_camera = rep.create.camera(
    position=(0.8, robot_base_y, 0.9),
    look_at=(0.8, robot_base_y + 5, 0.9)
)

# Create render product and annotator
render_product = rep.create.render_product(robot_camera, (640, 480))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([render_product])

# ==================== INITIALIZE ====================
world.reset()

print("⏳ Initializing simulation...")
for i in range(40):
    world.step(render=True)
    if i % 10 == 0:
        print(f"   {i}/40...")

print("\n✅ Environment ready!")
print("="*70)


# ==================== FUNCTIONS ====================

def capture_image():
    """Capture robot's view using pre-initialized render product"""
    try:
        rep.orchestrator.step()
        rgb_data = rgb_annot.get_data()

        if rgb_data is not None:
            img_array = np.array(rgb_data)

            if img_array.dtype == np.float32:
                img_array = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)

            if len(img_array.shape) == 3 and img_array.shape[2] == 4:
                img_array = img_array[:, :, :3]

            img = Image.fromarray(img_array)
            draw = ImageDraw.Draw(img)
            draw.text((10, 10), f"MINING ROBOT - FRAME {frame}", fill=(0, 255, 0))
            draw.text((10, 30), f"Y-POS: {current_y:.1f}m", fill=(0, 255, 0))

            buff = io.BytesIO()
            img.save(buff, format="JPEG", quality=85)
            return base64.b64encode(buff.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"⚠️  Capture error: {e}")

    return None


def analyze_hazards(img_b64):
    """Send to Gemini AI with payment support"""
    if PAYMENT_ENABLED and payment_client:
        # Use X402 payment client (async)
        return analyze_hazards_with_payment(img_b64)
    else:
        # Fallback to regular HTTP (no payment)
        return analyze_hazards_no_payment(img_b64)

def analyze_hazards_no_payment(img_b64):
    """Send to Gemini AI without payment (testing mode)"""
    try:
        response = requests.post(
            API_URL,
            json={"image_b64": img_b64, "mime_type": "image/jpeg"},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 402:
            print("⚠️  API requires payment but payment client not configured!")
            print("⚠️  Set ROBOT_PRIVATE_KEY environment variable to enable payments")
            return None
    except Exception as e:
        print(f"⚠️  API error: {e}")
    return None

def analyze_hazards_with_payment(img_b64):
    """Send to Gemini AI with X402 payment (async wrapper)"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(_analyze_hazards_async(img_b64))
        return result
    finally:
        loop.close()

async def _analyze_hazards_async(img_b64):
    """Async function to handle X402 payment"""
    try:
        print("💰 Initiating payment for hazard analysis...")
        
        async with x402HttpxClient(payment_client) as http:
            response = await http.post(
                API_URL,
                json={"image_b64": img_b64, "mime_type": "image/jpeg"},
                timeout=30.0
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Payment successful! 1 USDC charged")
                
                # Log transaction for submission
                # The x402 client handles the payment transparently
                print(f"🔗 Transaction logged (check X402 client logs for hash)")
                
                return result
            else:
                print(f"⚠️  API error: {response.status_code}")
                return None
                
    except Exception as e:
        print(f"⚠️  Payment/API error: {e}")
        return None


def move_robot(action, distance=ROBOT_SPEED):
    """Move robot forward/backward through the tunnel"""
    global current_y

    if action == "continue":
        current_y += distance
        print(f"🚗 Moving forward → {current_y:.1f}m")
    elif action == "proceed_caution":
        current_y += distance * 0.5
        print(f"⚠️  Proceeding cautiously → {current_y:.1f}m")
    elif action == "stop":
        print(f"🛑 STOP at {current_y:.1f}m - Hazard ahead!")
        return
    elif action == "evacuate":
        current_y -= distance * 1.5
        print(f"🚨 REVERSING! ← {current_y:.1f}m")

    # Move all robot parts by updating their Y position
    try:
        robot_prim = stage.GetPrimAtPath("/World/Robot")
        if robot_prim.IsValid():
            for child in robot_prim.GetChildren():
                xf = UsdGeom.Xformable(child)
                ops = xf.GetOrderedXformOps()
                if ops:
                    old_pos = ops[0].Get()
                    ops[0].Set(Gf.Vec3f(old_pos[0], current_y + (old_pos[1] - robot_base_y), old_pos[2]))
    except Exception as e:
        print(f"⚠️  Move error: {e}")


def update_status_light(color):
    """Change robot status light color"""
    try:
        if status_prim.IsValid():
            UsdGeom.Gprim(status_prim).CreateDisplayColorAttr([color])
    except Exception:
        pass


# ==================== MAIN LOOP ====================

print("\n🔌 Connecting to AI system...")
try:
    health = requests.get(f"{API_URL.replace('/analyze', '/health')}", timeout=5)
    print("✅ Gemini AI online!")
except Exception:
    print("⚠️  API offline - running in visual mode only")

print("\n🚀 STARTING AUTONOMOUS MINING OPERATION (BOX ROBOT)")
print("="*70)

frame = 0
last_analysis = 0
current_y = robot_base_y

try:
    while simulation_app.is_running():
        world.step(render=True)
        frame += 1

        if frame <= 5:
            print(f"   ✅ Loop iteration {frame}")

        # Continuous slow movement
        if frame % 5 == 0:
            move_robot("continue", 0.05)

        # Periodic AI analysis
        if frame - last_analysis >= ANALYSIS_INTERVAL:
            print(f"\n{'='*70}")
            print(f"📊 HAZARD SCAN #{frame//ANALYSIS_INTERVAL} | Position: {current_y:.1f}m")
            print(f"{'='*70}")

            update_status_light((0.9, 0.9, 0.0))

            img_b64 = capture_image()

            if img_b64:
                print(f"✅ Visual data acquired")

                result = analyze_hazards(img_b64)

                if result:
                    print(f"\n🤖 GEMINI AI ANALYSIS:")
                    print(f"   🎯 Hazard Type: {result['hazard_type'].upper()}")
                    print(f"   📈 Confidence: {result['confidence']:.0%}")
                    print(f"   🚦 Action: {result['recommended_action'].upper()}")
                    print(f"   💡 {result['details']}")

                    if result['hazard_detected']:
                        update_status_light((0.9, 0.1, 0.1))
                    else:
                        update_status_light((0.2, 0.9, 0.2))

                    if result['recommended_action'] in ["stop", "evacuate"]:
                        move_robot(result['recommended_action'])
                else:
                    print("⚠️  AI analysis timeout")
                    update_status_light((0.9, 0.5, 0.0))

            last_analysis = frame
            print(f"{'='*70}\n")

except KeyboardInterrupt:
    print("\n\n🛑 Operator override - Stopping robot")

except Exception as e:
    print(f"\n❌ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

finally:
    print("\n🔒 Powering down systems...")
    simulation_app.close()
    print("✅ Shutdown complete - See you underground! ⛏️")
