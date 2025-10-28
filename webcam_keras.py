# pip install opencv-python tensorflow
import cv2, time, numpy as np, tensorflow as tf

# --- load your trained model ---
MODEL_PATH = "./garbage-cls_img128_bs32_lr6e-08_ep100.keras"         # <- change if needed
model = tf.keras.models.load_model(MODEL_PATH)

# Class names in the same order used during training
CLASS_NAMES = ["battery","biological","cardboard","clothes","glass",
               "metal","paper","plastic","shoes","trash"]  # or load from a json you saved

# Use the model's expected input size
H, W = model.input_shape[1], model.input_shape[2]

# If your model ALREADY has a Rescaling(1/255) layer, keep this False.
# If it doesn't, set to True so we normalize here.
HAS_RESCALING = any(isinstance(l, tf.keras.layers.Rescaling) for l in model.layers)
NORMALIZE_INPUTS = not HAS_RESCALING

@tf.function
def infer(batch):
    # faster than model.predict in a tight loop
    return model(batch, training=False)

def preprocess_bgr(frame_bgr):
    # Convert to RGB, resize to model input
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32)
    if NORMALIZE_INPUTS:
        img /= 255.0
    return np.expand_dims(img, axis=0)  # (1, H, W, 3)

# ---------------- webcam loop ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam not found")

ema_conf = None  # optional smoothing
alpha = 0.6

t0, frames = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok: break

    batch = preprocess_bgr(frame)
    probs = infer(batch).numpy()[0]                 # softmax probs, shape (num_classes,)
    top1 = int(np.argmax(probs))
    conf = float(probs[top1])

    # (optional) smooth the confidence to avoid flicker
    ema_conf = conf if ema_conf is None else alpha*ema_conf + (1-alpha)*conf

    label = f"{CLASS_NAMES[top1]}  {ema_conf if ema_conf is not None else conf:.2f}"

    # draw overlay
    cv2.rectangle(frame, (5, 5), (420, 45), (0, 0, 0), -1)
    cv2.putText(frame, label, (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # show FPS
    frames += 1
    if frames % 20 == 0:
        fps = frames / (time.time() - t0)
        cv2.putText(frame, f"{fps:.1f} FPS", (frame.shape[1]-140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Keras classifier | webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
