
"use client";

import { ArrowUpRight, BrainCircuit } from "lucide-react";

type ModelLabCardProps = {
  datasetId: string | null;
};

export default function ModelLabCard({
  datasetId,
}: ModelLabCardProps) {
  return (
    <section className="workspace-section workspace-clean-section">
      <div className="workspace-clean-card">
        <div className="workspace-clean-symbol">
          <BrainCircuit size={30} />
        </div>

        <div className="workspace-clean-copy">
          <div className="workspace-eyebrow">
            11 / MACHINE LEARNING
          </div>

          <h2>
            Train the models.
            <br />
            <span>Understand the predictions.</span>
          </h2>

          <p>
            Train multiple machine-learning models, compare
            their performance, inspect feature importance
            and understand predictions using SHAP.
          </p>

          <div className="workspace-clean-points">
            <span>Model training</span>
            <span>Model comparison</span>
            <span>Feature importance</span>
            <span>SHAP explainability</span>
          </div>
        </div>

        <a
          className="workspace-clean-button"
          href={
            datasetId
              ? `/workspace/ml?id=${encodeURIComponent(datasetId)}`
              : "/workspace/ml"
          }
        >
          Open Model Lab
          <ArrowUpRight size={19} />
        </a>
      </div>
    </section>
  );
}
