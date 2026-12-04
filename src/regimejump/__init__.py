"""regimejump: regime timing with a statistical jump model, built on the shared ``quantcore`` package.

    config      JumpConfig = quantcore PipelineConfig + a ``regime`` section
    features    EWM mean / downside deviation / Sortino features of the asset's returns
    jump_model  the statistical jump model (fit by coordinate descent; online inference without look-ahead)
    strategy    JumpRegimeStrategy (long / cash), RandomRegimeStrategy (null), BuyAndHoldStrategy
    synthetic   simulated markets with known regimes
"""

__version__ = "0.1.0"
