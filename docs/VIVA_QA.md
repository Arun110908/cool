# COOLPREDICT X — Viva Voce Questions & Answers

1. **Q: How does CoolPredict X differ from your earlier CoolPredict v1 prototype?**  
   **A:** CoolPredict v1 was a single-file Streamlit demo with 2 LightGBM models on water-only synthetic data. CoolPredict X adds a modular `coolpredict_x` package, FastAPI backend, 6-strategy cooling engine, withdrawal-vs-consumption water accounting, Scope 2 carbon intelligence, 7-model benchmarking, quantile PIs + Mahalanobis OOD detection, NSGA-II Pareto optimization, SLA-constrained workload scheduling, IsolationForest predictive maintenance, MPC/Q-Learning/DQN-Lite controller benchmarking, 14 automated tests, and 15 functional dashboard pages.

2. **Q: Why does CoolPredict X not claim to be the first AI data-center cooling framework?**  
   **A:** Industrial systems like Google DeepMind's cooling control (2016, 2018) and Carbon-Intelligent Computing System (2023) and academic works like Li et al. (2023) and Jadhav & Liu (2026) already exist. CoolPredict X's defensible contribution is unifying explainable thermal forecasting (SHAP + uncertainty), water-stress-aware direct/indirect water accounting, 6-strategy cooling selection, and NSGA-II optimization in an open, reproducible laptop-runnable platform.

3. **Q: Why did Model Predictive Control (MPC) outperform Tabular Q-Learning and slightly edge out DQN-Lite in your controller benchmark?**  
   **A:** In our simulator, MPC uses a 4-step lookahead with exact thermal dynamics and explicit safety penalties (`4.93 L/step`, `0` violations), whereas Tabular Q-Learning suffers from state discretization (`2` violations) and DQN-Lite (`5.05 L/step`, `0` violations) must learn dynamics from scratch. Reporting this honestly demonstrates scientific rigor rather than forcing RL superiority.

4. **Q: How do you avoid double counting in the Water Intelligence Engine?**  
   **A:** Water *withdrawal* (total drawn, including blowdown) is reported separately from *consumption* (evaporated/lost). Total Water Footprint sums only *Direct Consumption + Indirect Electricity Water Footprint (EWIF)*.

5. **Q: How does the system handle Out-of-Distribution (OOD) inputs?**  
   **A:** It checks feature-wise Z-scores, training min/max bounds, and Mahalanobis distance against the training covariance matrix, downgrading certainty to `LOW_UNCERTAIN` and surfacing explicit operator warnings.
