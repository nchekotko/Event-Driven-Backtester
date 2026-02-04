"""
Main Backtesting Engine.

Orchestrates all components to run a complete backtest simulation.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Type
from uuid import uuid4

from src.analytics.performance import PerformanceAnalyzer
from src.core.event_queue import EventQueue
from src.core.events import (
    BarEvent,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
)
from src.data.base import DataHandler
from src.execution.handler import ExecutionHandler, SimulatedExecutionHandler
from src.execution.commission import CommissionModel, PerShareCommission
from src.execution.slippage import SlippageModel, FixedSlippageModel
from src.portfolio.portfolio import Portfolio
from src.risk.manager import RiskManager
from src.strategies.base import Strategy
from src.strategies.position_sizing import PositionSizer, FixedQuantitySizer


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""
    initial_capital: Decimal = Decimal('100000')
    commission_model: Optional[CommissionModel] = None
    slippage_model: Optional[SlippageModel] = None
    position_sizer: Optional[PositionSizer] = None
    risk_manager: Optional[RiskManager] = None
    log_frequency: int = 1000  # Log every N events
    enable_risk_checks: bool = True


class Backtester:
    """
    Main backtesting engine orchestrating all components.

    The backtester coordinates:
    - Data handler: Streams market data
    - Strategy: Generates trading signals
    - Execution: Processes orders and simulates fills
    - Portfolio: Tracks positions and PnL
    - Risk: Pre-trade risk checks

    Example usage:
        data_handler = CSVDataHandler(data_dir='./data', symbols=['AAPL'])
        strategy = MomentumStrategy(lookback=20)

        backtester = Backtester(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
            strategy=strategy,
        )

        analyzer = backtester.run()
        analyzer.print_report()
    """

    def __init__(
        self,
        initial_capital: Decimal,
        data_handler: DataHandler,
        strategy: Strategy,
        execution_handler: Optional[ExecutionHandler] = None,
        risk_manager: Optional[RiskManager] = None,
        config: Optional[BacktestConfig] = None,
    ) -> None:
        """
        Initialize backtester.

        Args:
            initial_capital: Starting capital
            data_handler: Data handler for market data
            strategy: Trading strategy
            execution_handler: Execution handler (default: simulated)
            risk_manager: Risk manager (optional)
            config: Backtest configuration
        """
        self.config = config or BacktestConfig(initial_capital=initial_capital)

        # Event queue
        self.events = EventQueue()

        # Components
        self.data_handler = data_handler
        self.portfolio = Portfolio(initial_capital, data_handler)

        # Set up execution handler
        if execution_handler:
            self.execution_handler = execution_handler
        else:
            self.execution_handler = SimulatedExecutionHandler(
                events=self.events,
                commission_model=self.config.commission_model or PerShareCommission(),
                slippage_model=self.config.slippage_model or FixedSlippageModel(5.0),
            )

        # Set event queue reference
        self.execution_handler.events = self.events

        # Set up strategy
        self.strategy = strategy
        self.strategy.events = self.events
        self.strategy.data = data_handler
        self.strategy.portfolio = self.portfolio

        # Set position sizer
        if self.config.position_sizer:
            self.strategy.position_sizer = self.config.position_sizer
        elif self.strategy.position_sizer is None:
            self.strategy.position_sizer = FixedQuantitySizer(100)

        # Risk manager
        self.risk_manager = risk_manager or self.config.risk_manager

        # State
        self._running = False
        self._events_processed = 0
        self._start_time: Optional[datetime] = None

    def run(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        show_progress: bool = True,
    ) -> PerformanceAnalyzer:
        """
        Execute the backtest.

        Args:
            start_date: Start of backtest period
            end_date: End of backtest period
            show_progress: Whether to print progress updates

        Returns:
            PerformanceAnalyzer with results
        """
        if show_progress:
            print("Initializing backtest...")

        self._running = True
        self._start_time = datetime.now()
        self._events_processed = 0

        # Load data
        self.data_handler.load_data(start_date=start_date, end_date=end_date)

        # Initialize event queue with market data
        self._initialize_data()

        if show_progress:
            print(f"Loaded {self.events.size} market events")
            print("Running backtest...")

        # Main event loop
        while self._running:
            event = self.events.get()

            if event is None:
                break

            self._process_event(event)
            self._events_processed += 1

            # Progress logging
            if show_progress and self._events_processed % self.config.log_frequency == 0:
                self._log_progress()

        if show_progress:
            elapsed = (datetime.now() - self._start_time).total_seconds()
            print(f"\nBacktest complete!")
            print(f"Processed {self._events_processed} events in {elapsed:.2f}s")
            print(f"Final portfolio value: ${float(self.portfolio.total_value):,.2f}")

        # Generate performance analysis
        analyzer = PerformanceAnalyzer(self.portfolio)
        return analyzer

    def _initialize_data(self) -> None:
        """Load all market data into event queue."""
        for event in self.data_handler.update_bars():
            self.events.put(event)

    def _process_event(self, event) -> None:
        """Process a single event based on its type."""
        if isinstance(event, MarketEvent):
            self._handle_market_event(event)
        elif isinstance(event, SignalEvent):
            self._handle_signal_event(event)
        elif isinstance(event, OrderEvent):
            self._handle_order_event(event)
        elif isinstance(event, FillEvent):
            self._handle_fill_event(event)

    def _handle_market_event(self, event: MarketEvent) -> None:
        """Process market data event."""
        # Update portfolio with latest prices
        self.portfolio.update_market_value(event.timestamp)

        # Update risk manager daily tracking
        if self.risk_manager:
            self.risk_manager.update_daily_tracking(event.timestamp, self.portfolio)

        # Let strategy process the event
        self.strategy.calculate_signals(event)

        # Process any pending orders that might fill
        self.execution_handler.process_market_event(event)

    def _handle_signal_event(self, event: SignalEvent) -> None:
        """Process trading signal."""
        # Convert signal to order
        order = self._signal_to_order(event)

        if order is None:
            return

        # Risk management check
        if self.risk_manager and self.config.enable_risk_checks:
            current_price = self.data_handler.get_current_price(event.symbol)
            if current_price is None:
                return

            passed, results = self.risk_manager.check_order(
                order,
                self.portfolio,
                current_price,
            )

            if not passed:
                # Order rejected by risk manager
                failed_checks = [r for r in results if not r.passed]
                return

        # Submit order to queue
        self.events.put(order)

    def _handle_order_event(self, event: OrderEvent) -> None:
        """Process order event."""
        self.execution_handler.execute_order(event)

    def _handle_fill_event(self, event: FillEvent) -> None:
        """Process fill event."""
        # Update portfolio
        self.portfolio.update_fill(event)

        # Notify strategy
        self.strategy.on_fill(event)

    def _signal_to_order(self, signal: SignalEvent) -> Optional[OrderEvent]:
        """Convert signal to order using position sizer."""
        # Get current price
        current_price = self.data_handler.get_current_price(signal.symbol)
        if current_price is None:
            return None

        # Determine order side
        if signal.signal_type in ['LONG', 'EXIT_SHORT']:
            side = 'BUY'
        elif signal.signal_type in ['SHORT', 'EXIT_LONG']:
            side = 'SELL'
        elif signal.signal_type == 'EXIT':
            # Exit existing position
            pos = self.portfolio.get_position(signal.symbol)
            if pos is None or pos.quantity == 0:
                return None
            side = 'SELL' if pos.quantity > 0 else 'BUY'
        else:
            return None

        # Calculate quantity
        if signal.signal_type in ['EXIT', 'EXIT_LONG', 'EXIT_SHORT']:
            # Exit entire position
            pos = self.portfolio.get_position(signal.symbol)
            quantity = abs(pos.quantity) if pos else 0
        else:
            # Use position sizer
            sizer = self.strategy.position_sizer
            if sizer:
                quantity = sizer.calculate_quantity(
                    signal,
                    self.portfolio,
                    current_price,
                    {},
                )
            else:
                quantity = 100  # Default

        if quantity <= 0:
            return None

        # Create order
        order = OrderEvent(
            timestamp=signal.timestamp,
            event_id=uuid4(),
            order_id=uuid4(),
            symbol=signal.symbol,
            order_type='MARKET',
            side=side,
            quantity=quantity,
            limit_price=None,
            stop_price=None,
            time_in_force='DAY',
        )

        return order

    def _log_progress(self) -> None:
        """Log backtest progress."""
        elapsed = (datetime.now() - self._start_time).total_seconds()
        events_per_sec = self._events_processed / elapsed if elapsed > 0 else 0

        print(
            f"  Events: {self._events_processed:,} | "
            f"Portfolio: ${float(self.portfolio.total_value):,.0f} | "
            f"Speed: {events_per_sec:.0f}/s"
        )

    def stop(self) -> None:
        """Stop the backtest."""
        self._running = False


class BacktestRunner:
    """
    Utility class for running multiple backtests with different parameters.

    Useful for parameter optimization and walk-forward analysis.
    """

    def __init__(
        self,
        data_handler_class: Type[DataHandler],
        strategy_class: Type[Strategy],
        base_config: BacktestConfig,
    ) -> None:
        """
        Initialize backtest runner.

        Args:
            data_handler_class: Data handler class to instantiate
            strategy_class: Strategy class to instantiate
            base_config: Base configuration for all runs
        """
        self.data_handler_class = data_handler_class
        self.strategy_class = strategy_class
        self.base_config = base_config

    def run_parameter_sweep(
        self,
        data_handler_kwargs: Dict[str, Any],
        parameter_grid: Dict[str, List[Any]],
    ) -> List[Dict[str, Any]]:
        """
        Run backtests across parameter grid.

        Args:
            data_handler_kwargs: Arguments for data handler
            parameter_grid: Dictionary of parameter names to lists of values

        Returns:
            List of results for each parameter combination
        """
        import itertools

        # Generate all combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())
        combinations = list(itertools.product(*param_values))

        results = []

        for combo in combinations:
            params = dict(zip(param_names, combo))
            print(f"Running backtest with parameters: {params}")

            # Create components
            data_handler = self.data_handler_class(**data_handler_kwargs)
            strategy = self.strategy_class(**params)

            # Run backtest
            backtester = Backtester(
                initial_capital=self.base_config.initial_capital,
                data_handler=data_handler,
                strategy=strategy,
                config=self.base_config,
            )

            analyzer = backtester.run(show_progress=False)
            report = analyzer.generate_report()

            # Store results
            results.append({
                'parameters': params,
                'summary': report.get('summary', {}),
                'risk_metrics': report.get('risk_metrics', {}),
                'trade_analysis': report.get('trade_analysis', {}),
            })

        return results
