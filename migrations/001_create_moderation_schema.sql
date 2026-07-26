-- Create moderation_images table
CREATE TABLE IF NOT EXISTS public.moderation_images (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  filename      TEXT NOT NULL,
  original_path TEXT NOT NULL,
  width         INTEGER,
  height        INTEGER,
  file_size     INTEGER,
  sha256_hash   TEXT,
  created_at    TIMESTAMPTZ DEFAULT now()
);

-- Create moderation_predictions table
CREATE TABLE IF NOT EXISTS public.moderation_predictions (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  image_id        UUID REFERENCES public.moderation_images(id) ON DELETE CASCADE,
  model_version   TEXT NOT NULL,
  predicted_label TEXT NOT NULL,
  confidence      REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
  all_scores      JSONB,
  inference_time_ms INTEGER,
  is_correct      BOOLEAN,
  created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_pred_model_version ON public.moderation_predictions(model_version);
CREATE INDEX IF NOT EXISTS idx_pred_label ON public.moderation_predictions(predicted_label);

-- Create moderation_model_versions table
CREATE TABLE IF NOT EXISTS public.moderation_model_versions (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  version         TEXT NOT NULL UNIQUE,
  architecture    TEXT NOT NULL,
  num_classes     INTEGER NOT NULL,
  class_names     TEXT[] NOT NULL,
  dataset_info    JSONB,
  hyperparams     JSONB,
  val_accuracy    REAL,
  val_f1_score    REAL,
  model_path      TEXT,
  created_at      TIMESTAMPTZ DEFAULT now()
);

-- Create moderation_training_metrics table
CREATE TABLE IF NOT EXISTS public.moderation_training_metrics (
  id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  model_version_id    UUID REFERENCES public.moderation_model_versions(id) ON DELETE CASCADE,
  epoch               INTEGER NOT NULL,
  train_loss          REAL,
  train_accuracy      REAL,
  val_loss            REAL,
  val_accuracy        REAL,
  learning_rate       REAL,
  epoch_duration_sec  REAL,
  created_at          TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_metrics_version ON public.moderation_training_metrics(model_version_id);

-- Create moderation_feedback table
CREATE TABLE IF NOT EXISTS public.moderation_feedback (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  prediction_id   UUID REFERENCES public.moderation_predictions(id) ON DELETE CASCADE,
  corrected_label TEXT NOT NULL,
  notes           TEXT,
  created_at      TIMESTAMPTZ DEFAULT now()
);
