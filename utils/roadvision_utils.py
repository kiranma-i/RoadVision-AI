import tensorflow as tf
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from tensorflow.keras import layers, Model

def conv_block(x, filters, kernel_size=3, strides=1):

    x = layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.LeakyReLU(
        negative_slope=0.1
    )(x)

    return x


def detection_head(x):

    x = conv_block(x, 256, kernel_size=3)

    x = conv_block(x, 128, kernel_size=1)

    x = layers.Conv2D(
        filters=NUM_ANCHORS * VALUES_PER_ANCHOR,
        kernel_size=1,
        padding="same",
        activation=None,
        name="detection_predictions"
    )(x)

    outputs = layers.Reshape(
        TARGET_SHAPE,
        name="detection_output"
    )(x)

    return outputs


def build_scratch_cnn():

    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
        name="input_image"
    )

    # Feature extraction backbone
    x = conv_block(inputs, 32, strides=2)

    x = conv_block(x, 64, strides=2)

    x = conv_block(x, 128, strides=2)
    x = conv_block(x, 128)

    x = conv_block(x, 256, strides=2)
    x = conv_block(x, 256)

    x = conv_block(x, 512)
    x = conv_block(x, 512)

    # Object detection head
    outputs = detection_head(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="Scratch_CNN_Detector"
    )

    return model


def build_mobilenet_detector():

    # Input layer
    inputs = tf.keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
        name="input_image"
    )

    # Convert pixel range from [0, 1] to [-1, 1]
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_preprocessing"
    )(inputs)

    # Extract pretrained features
    x = mobilenet_feature_extractor(
        x,
        training=False
    )

    # Attach existing detection head
    outputs = detection_head(x)

    # Create complete model
    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2_Detector"
    )

    return model


def decode_predictions(raw_predictions):

    raw_predictions = tf.cast(
        raw_predictions, tf.float32
    )

    # Separate prediction components
    raw_xy = raw_predictions[..., 0:2]
    raw_wh = raw_predictions[..., 2:4]
    raw_objectness = raw_predictions[..., 4:5]
    raw_classes = raw_predictions[..., 5:]

    # Generate grid coordinates
    grid_x, grid_y = tf.meshgrid(
        tf.range(GRID_SIZE),
        tf.range(GRID_SIZE)
    )

    grid = tf.stack([grid_x, grid_y], axis=-1)

    grid = tf.cast(grid, tf.float32)

    grid = tf.reshape(
        grid,
        (1, GRID_SIZE, GRID_SIZE, 1, 2)
    )

    # Reshape anchor dimensions
    anchors = tf.constant(
        ANCHORS, dtype=tf.float32
    )

    anchors = tf.reshape(
        anchors,
        (1, 1, 1, NUM_ANCHORS, 2)
    )

    # Decode bounding box centers
    box_xy = (
        tf.sigmoid(raw_xy) + grid
    ) / GRID_SIZE

    # Decode bounding box dimensions
    box_wh = tf.exp(
        tf.clip_by_value(raw_wh, -8.0, 8.0)
    ) * anchors

    # Convert center format to corner format
    box_min = box_xy - box_wh / 2
    box_max = box_xy + box_wh / 2

    boxes = tf.concat(
        [box_min, box_max], axis=-1
    )

    # Calculate objectness probabilities
    objectness = tf.sigmoid(raw_objectness)

    # Calculate class probabilities
    class_probs = tf.nn.softmax(
        raw_classes, axis=-1
    )

    return box_xy, box_wh, boxes, objectness, class_probs


def ciou_loss(true_xy, true_wh, pred_xy, pred_wh):

    # Convert actual boxes into corner coordinates
    true_min = true_xy - true_wh / 2
    true_max = true_xy + true_wh / 2

    # Convert predicted boxes into corner coordinates
    pred_min = pred_xy - pred_wh / 2
    pred_max = pred_xy + pred_wh / 2

    # 1. Calculate intersection area
    intersection_min = tf.maximum(true_min, pred_min)
    intersection_max = tf.minimum(true_max, pred_max)

    intersection_wh = tf.maximum(
        intersection_max - intersection_min, 0.0
    )

    intersection_area = (
        intersection_wh[..., 0] *
        intersection_wh[..., 1]
    )

    # Calculate union area
    true_area = true_wh[..., 0] * true_wh[..., 1]
    pred_area = pred_wh[..., 0] * pred_wh[..., 1]

    union_area = true_area + pred_area - intersection_area

    iou = intersection_area / (union_area + EPSILON)

    # 2. Calculate squared center distance
    center_distance = tf.reduce_sum(
        tf.square(true_xy - pred_xy),
        axis=-1
    )

    # Calculate enclosing bounding box
    enclosing_min = tf.minimum(true_min, pred_min)
    enclosing_max = tf.maximum(true_max, pred_max)

    enclosing_wh = enclosing_max - enclosing_min

    diagonal = tf.reduce_sum(
        tf.square(enclosing_wh),
        axis=-1
    )

    # 3. Calculate aspect ratio difference
    true_ratio = tf.atan(
        true_wh[..., 0] / (true_wh[..., 1] + EPSILON)
    )

    pred_ratio = tf.atan(
        pred_wh[..., 0] / (pred_wh[..., 1] + EPSILON)
    )

    v = (4.0 / np.pi**2) * tf.square(
        true_ratio - pred_ratio
    )

    alpha = tf.stop_gradient(
        v / (1.0 - iou + v + EPSILON)
    )

    # Calculate final CIoU loss
    loss = (
        1.0 - iou
        + center_distance / (diagonal + EPSILON)
        + alpha * v
    )

    return loss


def focal_objectness_loss(y_true, logits):

    y_true = tf.cast(y_true, tf.float32)
    logits = tf.cast(logits, tf.float32)

    # Convert raw predictions into probabilities
    probabilities = tf.sigmoid(logits)

    # Calculate binary cross-entropy
    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    # Probability assigned to the correct label
    p_t = (
        y_true * probabilities
        + (1 - y_true) * (1 - probabilities)
    )

    # Calculate balancing factor
    alpha_t = (
        y_true * FOCAL_ALPHA
        + (1 - y_true) * (1 - FOCAL_ALPHA)
    )

    # Calculate focusing factor
    focal_weight = tf.pow(
        1 - p_t, FOCAL_GAMMA
    )

    # Calculate focal loss
    loss = alpha_t * focal_weight * bce

    return loss


def weighted_classification_loss(y_true, logits):

    y_true = tf.cast(y_true, tf.float32)
    logits = tf.cast(logits, tf.float32)

    # Calculate categorical cross-entropy
    cross_entropy = tf.nn.softmax_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    # Retrieve the weight of the actual class
    weights = tf.reduce_sum(
        y_true * CLASS_WEIGHTS,
        axis=-1
    )

    # Apply class weights
    return cross_entropy * weights


def detection_loss_v2(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Extract actual values
    true_xy = y_true[..., 0:2]
    true_wh = y_true[..., 2:4]
    true_objectness = y_true[..., 4]
    true_classes = y_true[..., 5:]

    # Decode predicted values
    pred_xy, pred_wh, _, _, _ = decode_predictions(y_pred)

    pred_objectness = y_pred[..., 4]
    pred_classes = y_pred[..., 5:]

    # Identify positive and negative anchors
    positive_mask = true_objectness == 1
    negative_mask = true_objectness == 0

    num_positive = tf.maximum(
        tf.reduce_sum(true_objectness), 1.0
    )

    num_negative = tf.maximum(
        tf.reduce_sum(1.0 - true_objectness), 1.0
    )

    # Bounding box loss
    box_loss = ciou_loss(
        tf.boolean_mask(true_xy, positive_mask),
        tf.boolean_mask(true_wh, positive_mask),
        tf.boolean_mask(pred_xy, positive_mask),
        tf.boolean_mask(pred_wh, positive_mask)
    )

    box_loss = tf.reduce_sum(box_loss) / num_positive

    # Objectness loss
    objectness_losses = focal_objectness_loss(
        true_objectness,
        pred_objectness
    )

    positive_obj_loss = tf.reduce_sum(
        tf.boolean_mask(objectness_losses, positive_mask)
    ) / num_positive

    negative_obj_loss = tf.reduce_sum(
        tf.boolean_mask(objectness_losses, negative_mask)
    ) / num_negative

    # Classification loss
    class_loss = weighted_classification_loss(
        tf.boolean_mask(true_classes, positive_mask),
        tf.boolean_mask(pred_classes, positive_mask)
    )

    class_loss = tf.reduce_sum(class_loss) / num_positive

    # Combined detection loss
    total_loss = (
        V2_BOX_WEIGHT * box_loss
        + V2_POS_OBJ_WEIGHT * positive_obj_loss
        + V2_NEG_OBJ_WEIGHT * negative_obj_loss
        + V2_CLASS_WEIGHT * class_loss
    )

    return total_loss


def train_detector(model, loss_function, config, save_dir):

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Configure optimizer
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config["learning_rate"],
        global_clipnorm=config["gradient_clipnorm"]
    )

    # Compile model
    model.compile(
        optimizer=optimizer,
        loss=loss_function,
        jit_compile=False
    )

    # Configure callbacks
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_dir / "best.weights.h5"),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(save_dir / "training_history.csv")
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]

    # Record training start time
    start_time = time.perf_counter()

    # Train model
    history = model.fit(
        train_detection_ds,
        validation_data=val_detection_ds,
        epochs=config["epochs"],
        callbacks=callbacks,
        verbose=1
    )

    # Calculate training duration
    training_time = time.perf_counter() - start_time

    # Save final weights
    model.save_weights(
        str(save_dir / "final.weights.h5")
    )

    # Save training information
    training_info = {
        "training_time_seconds": training_time,
        "training_time_minutes": training_time / 60,
        "epochs_completed": len(history.epoch)
    }

    with open(save_dir / "training_time.json", "w") as file:
        json.dump(training_info, file, indent=4)

    # Restore best validation-loss weights
    model.load_weights(
        str(save_dir / "best.weights.h5")
    )

    return history, training_info


def calculate_iou(box1, box2):

    # Intersection coordinates
    xmin = max(box1[0], box2[0])
    ymin = max(box1[1], box2[1])
    xmax = min(box1[2], box2[2])
    ymax = min(box1[3], box2[3])

    # Intersection area
    intersection = (
        max(0, xmax - xmin) *
        max(0, ymax - ymin)
    )

    # Individual bounding box areas
    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    # Union area
    union = area1 + area2 - intersection

    # Calculate IoU
    return intersection / union if union > 0 else 0.0


def postprocess_predictions(
    raw_predictions,
    confidence_threshold=0.25,
    iou_threshold=0.50,
    max_detections=100
):

    # Decode raw model predictions
    _, _, boxes, objectness, class_probs = (
        decode_predictions(raw_predictions)
    )

    # Calculate final confidence scores
    scores = objectness * class_probs

    # Reshape predictions
    boxes = tf.reshape(
        boxes, (-1, TOTAL_PREDICTIONS, 4)
    )

    scores = tf.reshape(
        scores, (-1, TOTAL_PREDICTIONS, NUM_CLASSES)
    )

    # Convert XYXY to TensorFlow's YXYX format
    boxes = tf.gather(
        boxes, [1, 0, 3, 2], axis=-1
    )

    # Keep coordinates within image boundaries
    boxes = tf.clip_by_value(boxes, 0.0, 1.0)

    boxes = tf.expand_dims(boxes, axis=2)

    # Apply Non-Maximum Suppression
    results = tf.image.combined_non_max_suppression(
        boxes=boxes,
        scores=scores,
        max_output_size_per_class=max_detections,
        max_total_size=max_detections,
        iou_threshold=iou_threshold,
        score_threshold=confidence_threshold,
        clip_boxes=True
    )

    # Convert back to XYXY format
    final_boxes = tf.gather(
        results.nmsed_boxes,
        [1, 0, 3, 2],
        axis=-1
    )

    return (
        final_boxes,
        results.nmsed_scores,
        tf.cast(results.nmsed_classes, tf.int32),
        results.valid_detections
    )


def collect_predictions(model, dataset):

    all_predictions = []
    all_ground_truths = []

    image_id = 0

    for images, targets in dataset:

        # Generate model predictions
        raw_predictions = model(
            images, training=False
        )

        # Apply post-processing
        boxes, scores, classes, valid_counts = (
            postprocess_predictions(
                raw_predictions,
                confidence_threshold=0.001,
                iou_threshold=0.5,
                max_detections=100
            )
        )

        # Convert tensors to NumPy arrays
        boxes = boxes.numpy()
        scores = scores.numpy()
        classes = classes.numpy()
        valid_counts = valid_counts.numpy()

        true_boxes = targets["boxes"].numpy()
        true_labels = targets["labels"].numpy()

        # Process individual images
        for i in range(len(images)):

            count = int(valid_counts[i])

            # Store predictions
            all_predictions.append({
                "image_id": image_id,
                "boxes": boxes[i][:count],
                "scores": scores[i][:count],
                "labels": classes[i][:count]
            })

            # Remove padded ground truth labels
            valid_mask = true_labels[i] >= 0

            # Store actual annotations
            all_ground_truths.append({
                "image_id": image_id,
                "boxes": true_boxes[i][valid_mask],

                "labels": true_labels[i][valid_mask]
            })

            image_id += 1

    return all_predictions, all_ground_truths


def match_predictions(
    prediction,
    ground_truth,
    confidence_threshold=0.25,
    iou_threshold=0.5
):

    # Filter predictions by confidence
    mask = prediction["scores"] >= confidence_threshold

    pred_boxes = prediction["boxes"][mask]
    pred_scores = prediction["scores"][mask]
    pred_labels = prediction["labels"][mask]

    true_boxes = ground_truth["boxes"]
    true_labels = ground_truth["labels"]

    # Sort predictions by descending confidence
    order = np.argsort(-pred_scores)

    matched_ground_truths = set()

    tp = 0
    fp = 0

    for pred_idx in order:

        best_iou = 0.0
        best_match = -1

        for true_idx in range(len(true_boxes)):

            # Skip already matched objects
            if true_idx in matched_ground_truths:
                continue

            # Check class compatibility
            if pred_labels[pred_idx] != true_labels[true_idx]:
                continue

            # Calculate bounding box overlap
            iou = calculate_iou(
                pred_boxes[pred_idx],
                true_boxes[true_idx]
            )

            if iou > best_iou:
                best_iou = iou
                best_match = true_idx

        # Determine correct or incorrect detection
        if best_match != -1 and best_iou >= iou_threshold:

            tp += 1
            matched_ground_truths.add(best_match)

        else:
            fp += 1

    # Count undetected objects
    fn = len(true_boxes) - len(matched_ground_truths)

    return tp, fp, fn


def calculate_detection_metrics(
    all_predictions,
    all_ground_truths,
    confidence_threshold=0.25,
    iou_threshold=0.5
):

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Match predictions with ground truth
    for prediction, ground_truth in zip(
        all_predictions, all_ground_truths
    ):

        tp, fp, fn = match_predictions(
            prediction,
            ground_truth,
            confidence_threshold,
            iou_threshold
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Calculate precision
    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    # Calculate recall
    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    # Calculate F1-score
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_score
    }


def calculate_average_precision(
    all_predictions,
    all_ground_truths,
    class_id,
    iou_threshold=0.5
):

    ground_truths = {}
    matched = {}
    total_objects = 0
    detections = []

    # Collect ground truth objects for the selected class
    for gt in all_ground_truths:

        image_id = gt["image_id"]
        mask = gt["labels"] == class_id

        ground_truths[image_id] = gt["boxes"][mask]
        matched[image_id] = set()

        total_objects += len(ground_truths[image_id])

    # Handle classes without ground truth objects
    if total_objects == 0:
        return np.nan

    # Collect predictions for the selected class
    for prediction in all_predictions:

        mask = prediction["labels"] == class_id

        for box, score in zip(
            prediction["boxes"][mask],
            prediction["scores"][mask]
        ):

            detections.append({
                "image_id": prediction["image_id"],
                "box": box,
                "score": score
            })

    # Sort predictions by descending confidence
    detections.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    if len(detections) == 0:
        return 0.0

    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))

    # Match predictions with ground truth objects
    for i, detection in enumerate(detections):

        image_id = detection["image_id"]

        best_iou = 0.0
        best_match = -1

        for j, true_box in enumerate(
            ground_truths[image_id]
        ):

            if j in matched[image_id]:
                continue

            iou = calculate_iou(
                detection["box"],
                true_box
            )

            if iou > best_iou:
                best_iou = iou
                best_match = j

        if best_match != -1 and best_iou >= iou_threshold:

            tp[i] = 1
            matched[image_id].add(best_match)

        else:
            fp[i] = 1

    # Calculate cumulative true and false positives
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    # Calculate precision and recall
    recall = cumulative_tp / total_objects

    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1e-8
    )

    # Calculate 101-point interpolated AP
    recall_thresholds = np.linspace(0, 1, 101)

    interpolated_precision = []

    for threshold in recall_thresholds:

        valid_precision = precision[recall >= threshold]

        interpolated_precision.append(
            np.max(valid_precision)
            if len(valid_precision) > 0 else 0.0
        )

    return float(np.mean(interpolated_precision))


def calculate_map(all_predictions, all_ground_truths):

    # Define IoU thresholds
    iou_thresholds = np.linspace(0.50, 0.95, 10)

    # Store AP values for every class and threshold
    ap_results = np.zeros(
        (NUM_CLASSES, len(iou_thresholds))
    )

    # Calculate AP for each class
    for class_id in range(NUM_CLASSES):

        for i, iou_threshold in enumerate(iou_thresholds):

            ap_results[class_id, i] = (
                calculate_average_precision(
                    all_predictions,
                    all_ground_truths,
                    class_id,
                    iou_threshold
                )
            )

    # Calculate overall mAP
    map50 = np.nanmean(ap_results[:, 0])
    map50_95 = np.nanmean(ap_results)

    # Store class-wise results
    class_results = []

    for class_id in range(NUM_CLASSES):

        class_results.append({
            "Class": class_names[class_id],
            "AP@50": ap_results[class_id, 0],
            "AP@50-95": np.nanmean(ap_results[class_id])
        })

    class_ap_df = pd.DataFrame(class_results)

    return {
        "mAP@50": float(map50),
        "mAP@50-95": float(map50_95),
        "Class-wise AP": class_ap_df
    }


def evaluate_detector(
    model,
    dataset,
    model_name,
    confidence_threshold=0.25
):

    print(f"Evaluating {model_name}...")

    start_time = time.perf_counter()

    # Collect predictions and actual annotations
    predictions, ground_truths = collect_predictions(
        model, dataset
    )

    # Calculate Precision, Recall and F1-score
    detection_metrics = calculate_detection_metrics(
        predictions,
        ground_truths,
        confidence_threshold=confidence_threshold,
        iou_threshold=0.5
    )

    # Calculate mAP
    map_metrics = calculate_map(
        predictions,
        ground_truths
    )

    evaluation_time = time.perf_counter() - start_time

    # Combine evaluation results
    results = {
        "Model": model_name,
        **detection_metrics,
        "mAP@50": map_metrics["mAP@50"],
        "mAP@50-95": map_metrics["mAP@50-95"],
        "Parameters": model.count_params(),
        "Evaluated Images": len(ground_truths),
        "Confidence Threshold": confidence_threshold,
        "Evaluation Time (seconds)": evaluation_time
    }

    return (
        results,
        map_metrics["Class-wise AP"],
        predictions,
        ground_truths
    )




def configure_utils(
    dataset_config,
    class_mapping_names,
    train_dataset=None,
    val_dataset=None,
    feature_extractor=None
):

    global IMG_SIZE, CHANNELS, GRID_SIZE
    global NUM_ANCHORS, NUM_CLASSES, ANCHORS
    global TARGET_SHAPE, VALUES_PER_ANCHOR
    global TOTAL_PREDICTIONS, CLASS_WEIGHTS
    global EPSILON, FOCAL_ALPHA, FOCAL_GAMMA
    global V2_BOX_WEIGHT, V2_POS_OBJ_WEIGHT
    global V2_NEG_OBJ_WEIGHT, V2_CLASS_WEIGHT
    global class_names
    global train_detection_ds, val_detection_ds
    global mobilenet_feature_extractor

    # Image configuration
    IMG_SIZE = dataset_config["img_size"]
    CHANNELS = dataset_config["channels"]

    # Class configuration
    class_names = {
        int(key): value
        for key, value in class_mapping_names.items()
    }

    NUM_CLASSES = len(class_names)

    # Detection configuration
    GRID_SIZE = dataset_config["grid_size"]
    NUM_ANCHORS = dataset_config["num_anchors"]

    ANCHORS = np.array(
        dataset_config["anchors"],
        dtype=np.float32
    )

    TARGET_SHAPE = tuple(dataset_config["target_shape"])

    VALUES_PER_ANCHOR = 5 + NUM_CLASSES

    TOTAL_PREDICTIONS = (
        GRID_SIZE * GRID_SIZE * NUM_ANCHORS
    )

    CLASS_WEIGHTS = tf.constant(
        dataset_config["class_weights"],
        dtype=tf.float32
    )

    # Loss configuration
    EPSILON = 1e-7
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0

    V2_BOX_WEIGHT = 5.0
    V2_POS_OBJ_WEIGHT = 1.0
    V2_NEG_OBJ_WEIGHT = 5.0
    V2_CLASS_WEIGHT = 1.0

    # Training datasets
    train_detection_ds = train_dataset
    val_detection_ds = val_dataset

    # MobileNetV2 feature extractor
    mobilenet_feature_extractor = feature_extractor


import random
from PIL import Image

def preprocess_image(image_path):

    # Load image and ensure RGB format
    with Image.open(image_path) as image:

        image = image.convert("RGB")

        # Resize image
        image = image.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.BILINEAR
        )

        # Convert image into NumPy array
        image = np.array(image, dtype=np.float32)

        # Normalize pixel values
        image = image / 255.0

    return image


def prepare_sample(record):

    # Preprocess the image
    image = preprocess_image(record["image_path"])

    # Convert bounding boxes into NumPy array
    boxes = np.array(
        record["normalized_boxes"],
        dtype=np.float32
    ).reshape(-1, 4)

    # Convert class labels into NumPy array
    labels = np.array(
        record["labels"],
        dtype=np.int32
    )

    return image, boxes, labels


def dataset_generator(records, shuffle=False):

    records = records.copy()

    if shuffle:
        random.shuffle(records)

    for record in records:

        image, boxes, labels = prepare_sample(record)

        yield image, {
            "boxes": boxes,
            "labels": labels
        }


def create_dataset(records, shuffle=False):

    dataset = tf.data.Dataset.from_generator(
        lambda: dataset_generator(records, shuffle),
        output_signature=output_signature
    )

    return dataset.apply(
        tf.data.experimental.assert_cardinality(len(records))
    )


def create_padded_batches(dataset):

    dataset = dataset.padded_batch(
        BATCH_SIZE,

        padded_shapes=(
            (IMG_SIZE, IMG_SIZE, CHANNELS),
            {
                "boxes": (None, 4),
                "labels": (None,)
            }
        ),

        padding_values=(
            tf.constant(0.0, dtype=tf.float32),
            {
                "boxes": tf.constant(0.0, dtype=tf.float32),
                "labels": tf.constant(-1, dtype=tf.int32)
            }
        ),

        drop_remainder=False
    )

    return dataset


def augment_sample(image, targets):

    boxes = targets["boxes"]
    labels = targets["labels"]

    # Random horizontal flipping
    if tf.random.uniform(()) < 0.5:

        image = tf.image.flip_left_right(image)

        xmin, ymin, xmax, ymax = tf.unstack(
            boxes, axis=-1
        )

        boxes = tf.stack([
            1.0 - xmax,
            ymin,
            1.0 - xmin,
            ymax
        ], axis=-1)

    # Random brightness adjustment
    image = tf.image.random_brightness(
        image, max_delta=0.15
    )

    # Random contrast adjustment
    image = tf.image.random_contrast(
        image, lower=0.8, upper=1.2
    )

    # Maintain valid pixel range
    image = tf.clip_by_value(image, 0.0, 1.0)

    return image, {
        "boxes": boxes,
        "labels": labels
    }


def dimension_iou(boxes, anchors):

    # Calculate intersection dimensions
    intersection_width = np.minimum(
        boxes[:, None, 0],
        anchors[None, :, 0]
    )

    intersection_height = np.minimum(
        boxes[:, None, 1],
        anchors[None, :, 1]
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    # Calculate individual areas
    box_area = boxes[:, 0] * boxes[:, 1]

    anchor_area = anchors[:, 0] * anchors[:, 1]

    # Calculate union area
    union_area = (
        box_area[:, None]
        + anchor_area[None, :]
        - intersection_area
    )

    return intersection_area / np.maximum(union_area, 1e-8)


def encode_targets(boxes, labels):

    # Initialize empty detection targets
    targets = np.zeros(TARGET_SHAPE, dtype=np.float32)

    assigned = 0
    collisions = 0
    unassigned = 0

    for box, label in zip(boxes, labels):

        # Ignore padded annotations
        if label < 0:
            continue

        xmin, ymin, xmax, ymax = box

        # Calculate center and dimensions
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2

        width = xmax - xmin
        height = ymax - ymin

        # Identify grid cell
        grid_x = min(int(cx * GRID_SIZE), GRID_SIZE - 1)
        grid_y = min(int(cy * GRID_SIZE), GRID_SIZE - 1)

        # Calculate IoU with all anchors
        dimensions = np.array([[width, height]])

        iou_scores = dimension_iou(
            dimensions, ANCHORS
        )[0]

        # Rank anchors from best to worst
        ranked_anchors = np.argsort(iou_scores)[::-1]

        object_assigned = False

        # Find an available anchor
        for anchor_id in ranked_anchors:

            if targets[grid_y, grid_x, anchor_id, 4] == 0:

                targets[grid_y, grid_x, anchor_id, :4] = [
                    cx, cy, width, height
                ]

                # Set objectness
                targets[grid_y, grid_x, anchor_id, 4] = 1

                # One-hot encode the class
                targets[
                    grid_y, grid_x, anchor_id, 5 + int(label)
                ] = 1

                assigned += 1
                object_assigned = True

                break

            else:
                collisions += 1

        if not object_assigned:
            unassigned += 1

    return targets, assigned, collisions, unassigned


def encode_batch_targets(boxes, labels):

    batch_targets = []

    for image_boxes, image_labels in zip(boxes, labels):

        targets, _, _, _ = encode_targets(
            image_boxes,
            image_labels
        )

        batch_targets.append(targets)

    return np.stack(batch_targets).astype(np.float32)


def prepare_detection_batch(images, targets):

    # Convert annotations into detection targets
    encoded_targets = tf.numpy_function(
        func=encode_batch_targets,
        inp=[
            targets["boxes"],
            targets["labels"]
        ],
        Tout=tf.float32
    )

    # Define the expected tensor shape
    encoded_targets.set_shape(
        (None, *TARGET_SHAPE)
    )

    return images, encoded_targets




def configure_dataset_utils(dataset_config):

    global BATCH_SIZE, output_signature

    BATCH_SIZE = dataset_config["batch_size"]

    output_signature = (
        tf.TensorSpec(
            shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
            dtype=tf.float32
        ),
        {
            "boxes": tf.TensorSpec(
                shape=(None, 4),
                dtype=tf.float32
            ),
            "labels": tf.TensorSpec(
                shape=(None,),
                dtype=tf.int32
            )
        }
    )

