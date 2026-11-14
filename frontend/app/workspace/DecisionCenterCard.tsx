
"use client";

import { ArrowUpRight, Workflow } from "lucide-react";

type DecisionCenterCardProps = {
  datasetId: string | null;
};

export default function DecisionCenterCard({
  datasetId,
}: DecisionCenterCardProps) {
  return (
    <section className="workspace-section workspace-clean-section">
      <div className="workspace-clean-card">
        <div className="workspace-clean-symbol">
          <Workflow size={30} />
        </div>

        <div className="workspace-clean-copy">
          <div className="workspace-eyebrow">
            11 / DECISION INTELLIGENCE
          </div>

          <h2>
            Explore what happens.
            <br />
            <span>Before you make a move.</span>
          </h2>

          <p>
            Simulate business scenarios using trained
            machine-learning models. Compare predictions,
            understand feature impacts and make
            evidence-based decisions.
          </p>

          <div className="workspace-clean-points">
            <span>Scenario simulation</span>
            <span>ML predictions</span>
            <span>SHAP explanations</span>
            <span>Business insights</span>
          </div>
        </div>

        <a
          className="workspace-clean-button"
          href={
            datasetId
              ? `/workspace/decision?id=${encodeURIComponent(datasetId)}`
              : "/workspace/decision"
          }
        >
          Open Decision Center
          <ArrowUpRight size={19} />
        </a>
      </div>
    </section>
  );
}
