# -*- coding: utf-8 -*-
"""
extract_features.py — run the frozen VGG16 backbone once and cache 512-d features.

With a frozen backbone the convolutional features never change during training,
so there is no reason to recompute them every epoch. This runs VGG16 once over
the enhanced images and stores the global-average-pooled 512-d vector for each.
Training the MLP head on those vectors then takes seconds rather than hours.

Augmentation: because features are fixed, augmentation must be applied BEFORE
extraction. Use --n-aug to store extra augmented copies of every image. Copies
are tagged aug_index > 0 and must only ever be used for training - the training
script drops them from validation and test automatically.

    python extract_features.py --cache images.npy --split split_cv5.csv \
                               --n-aug 2 --out features.npy

Outputs:
    features.npy   (M, 512) float32
    features.csv   filepath, patient_id, label, fold, aug_index   (M rows)
"""

import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

IMG = 224
SEED = 42

# name -> (keras application class, preprocess module, output dim)
BACKBONES = {
    "vgg16":           ("VGG16",           "vgg16",           512),
    "resnet50":        ("ResNet50",        "resnet50",       2048),
    "densenet121":     ("DenseNet121",     "densenet",       1024),
    "efficientnetb0":  ("EfficientNetB0",  "efficientnet",   1280),
    "inceptionv3":     ("InceptionV3",     "inception_v3",   2048),
}

# must match train_cv.py Section 3.4 settings
AUG_ROTATION_DEG = 15.0
AUG_ZOOM = 0.10
AUG_HFLIP = True
AUG_VFLIP = True
AUG_BRIGHTNESS = 0.10


def build_augmenter():
    seq = []
    if AUG_HFLIP and AUG_VFLIP:
        seq.append(layers.RandomFlip("horizontal_and_vertical", seed=SEED))
    elif AUG_HFLIP:
        seq.append(layers.RandomFlip("horizontal", seed=SEED))
    elif AUG_VFLIP:
        seq.append(layers.RandomFlip("vertical", seed=SEED))
    if AUG_ROTATION_DEG:
        seq.append(layers.RandomRotation(AUG_ROTATION_DEG / 360.0,
                                         fill_mode="constant", fill_value=0.0, seed=SEED))
    if AUG_ZOOM:
        seq.append(layers.RandomZoom(AUG_ZOOM, AUG_ZOOM,
                                     fill_mode="constant", fill_value=0.0, seed=SEED))
    return models.Sequential(seq, name="augment")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="images.npy",
                    help="enhanced images from precompute_images.py")
    ap.add_argument("--split", default="split_cv5.csv")
    ap.add_argument("--cache-split", default=None, dest="cache_split",
                    help="the split file whose row order matches --cache (e.g. split_cv5.csv "
                         "for images.npy); needed when --split is a subset such as "
                         "split_cv5_dedup.csv")
    ap.add_argument("--n-aug", type=int, default=2, dest="n_aug",
                    help="augmented copies per image (0 = none)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--backbone", default="vgg16",
                    choices=sorted(BACKBONES), help="frozen feature extractor")
    ap.add_argument("--out", default=None,
                    help="default: features_<backbone>.npy")
    args = ap.parse_args()
    if args.out is None:
        args.out = "features_%s.npy" % args.backbone

    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(args.split).reset_index(drop=True)
    imgs = np.load(args.cache)
    if args.cache_split:                       # pick the cache rows of the --split files
        cs = pd.read_csv(args.cache_split).reset_index(drop=True)
        if len(cs) != len(imgs):
            raise SystemExit("cache has %d rows, cache-split has %d" % (len(imgs), len(cs)))
        pos = pd.Series(cs.index.values, index=cs.filepath.values)
        missing = set(df.filepath) - set(pos.index)
        if missing:
            raise SystemExit("%d files of --split are not in --cache-split" % len(missing))
        imgs = imgs[pos.loc[df.filepath].values]
        print("selected %d of %d cached images to match %s" % (len(imgs), len(cs), args.split))
    if len(imgs) != len(df):
        raise SystemExit("cache has %d rows, split has %d" % (len(imgs), len(df)))
    print("loaded %s  %s  %.0f MB" % (args.cache, imgs.shape, imgs.nbytes / 1e6))

    app_name, prep_mod, _dim = BACKBONES[args.backbone]
    AppCls = getattr(tf.keras.applications, app_name)
    preprocess = getattr(tf.keras.applications, prep_mod).preprocess_input

    base = AppCls(include_top=False, weights="imagenet",
                  input_shape=(IMG, IMG, 3))
    base.trainable = False
    extractor = models.Model(base.input,
                             layers.GlobalAveragePooling2D(name="gap")(base.output))
    print("backbone: %s (frozen)   output dim = %d"
          % (app_name, extractor.output_shape[-1]))

    augmenter = build_augmenter() if args.n_aug > 0 else None

    feats, rows = [], []
    n_passes = 1 + args.n_aug

    for a in range(n_passes):
        tag = "clean" if a == 0 else "augmented copy %d" % a
        print("\npass %d/%d (%s)" % (a + 1, n_passes, tag))
        for s in range(0, len(imgs), args.batch):
            chunk = imgs[s:s + args.batch]
            x = np.repeat(chunk[:, :, :, None], 3, axis=3).astype("float32")
            x = tf.convert_to_tensor(x)
            if a > 0:
                x = augmenter(x, training=True)
                if AUG_BRIGHTNESS:
                    x = tf.image.random_brightness(x, AUG_BRIGHTNESS * 255.0)
                x = tf.clip_by_value(x, 0.0, 255.0)
            x = preprocess(x)
            feats.append(extractor(x, training=False).numpy())
            if (s // args.batch) % 25 == 0:
                print("  %5d / %d" % (s, len(imgs)), flush=True)

        sub = df[["filepath", "patient_id", "label", "fold"]].copy()
        sub["aug_index"] = a
        rows.append(sub)

    F = np.concatenate(feats).astype("float32")
    R = pd.concat(rows, ignore_index=True)
    assert len(F) == len(R), (F.shape, R.shape)

    np.save(args.out, F)
    R.to_csv(args.out.replace(".npy", ".csv"), index=False)

    print("\nwrote %s  shape=%s  %.0f MB" % (args.out, F.shape, F.nbytes / 1e6))
    print("wrote %s  (%d rows: %d clean + %d augmented)"
          % (args.out.replace(".npy", ".csv"), len(R),
             int((R.aug_index == 0).sum()), int((R.aug_index > 0).sum())))


if __name__ == "__main__":
    main()