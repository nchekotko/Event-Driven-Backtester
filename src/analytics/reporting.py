"""
Report Generation utilities.

Provides formatted reports and optional visualization.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


class ReportGenerator:
    """
    Generate formatted reports from backtest results.

    Supports multiple output formats:
    - Text (console)
    - JSON
    - HTML
    - CSV
    """

    def __init__(self, report_data: Dict[str, Any]) -> None:
        """
        Initialize report generator.

        Args:
            report_data: Dictionary of performance metrics
        """
        self.data = report_data

    def to_text(self, include_trades: bool = False) -> str:
        """
        Generate text report.

        Args:
            include_trades: Whether to include individual trade details

        Returns:
            Formatted text report
        """
        lines = []
        lines.append("=" * 70)
        lines.append("BACKTEST PERFORMANCE REPORT")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 70)

        # Summary
        if 'summary' in self.data:
            lines.append("\n## SUMMARY")
            lines.append("-" * 40)
            s = self.data['summary']
            lines.append(f"{'Initial Capital:':<25} ${s.get('initial_capital', 0):>15,.2f}")
            lines.append(f"{'Final Value:':<25} ${s.get('final_value', 0):>15,.2f}")
            lines.append(f"{'Total Return:':<25} {s.get('total_return_pct', 0):>15.2f}%")
            lines.append(f"{'CAGR:':<25} {s.get('cagr_pct', 0):>15.2f}%")
            lines.append(f"{'Duration:':<25} {s.get('duration_days', 0):>15} days")

        # Risk Metrics
        if 'risk_metrics' in self.data:
            lines.append("\n## RISK METRICS")
            lines.append("-" * 40)
            r = self.data['risk_metrics']
            lines.append(f"{'Sharpe Ratio:':<25} {r.get('sharpe_ratio', 0):>15.3f}")
            lines.append(f"{'Sortino Ratio:':<25} {r.get('sortino_ratio', 0):>15.3f}")
            lines.append(f"{'Calmar Ratio:':<25} {r.get('calmar_ratio', 0):>15.3f}")
            lines.append(f"{'Max Drawdown:':<25} {r.get('max_drawdown', 0)*100:>15.2f}%")
            lines.append(f"{'Max DD Duration:':<25} {r.get('max_drawdown_duration', 0):>15} days")
            lines.append(f"{'Annualized Volatility:':<25} {r.get('annualized_volatility', 0)*100:>15.2f}%")
            lines.append(f"{'VaR (95%):':<25} {r.get('var_95', 0)*100:>15.2f}%")
            lines.append(f"{'CVaR (95%):':<25} {r.get('cvar_95', 0)*100:>15.2f}%")

        # Trade Analysis
        if 'trade_analysis' in self.data:
            lines.append("\n## TRADE ANALYSIS")
            lines.append("-" * 40)
            t = self.data['trade_analysis']
            lines.append(f"{'Total Trades:':<25} {t.get('total_trades', 0):>15}")
            lines.append(f"{'Winning Trades:':<25} {t.get('winning_trades', 0):>15}")
            lines.append(f"{'Losing Trades:':<25} {t.get('losing_trades', 0):>15}")
            lines.append(f"{'Win Rate:':<25} {t.get('win_rate_pct', 0):>15.1f}%")
            lines.append(f"{'Profit Factor:':<25} {t.get('profit_factor', 0):>15.2f}")
            lines.append(f"{'Average Win:':<25} ${t.get('avg_win', 0):>14,.2f}")
            lines.append(f"{'Average Loss:':<25} ${t.get('avg_loss', 0):>14,.2f}")
            lines.append(f"{'Largest Win:':<25} ${t.get('largest_win', 0):>14,.2f}")
            lines.append(f"{'Largest Loss:':<25} ${t.get('largest_loss', 0):>14,.2f}")
            lines.append(f"{'Expectancy:':<25} ${t.get('expectancy', 0):>14,.2f}")
            lines.append(f"{'Avg Holding Period:':<25} {t.get('avg_holding_period_days', 0):>15.1f} days")

        # Drawdown Analysis
        if 'drawdown_analysis' in self.data:
            lines.append("\n## DRAWDOWN ANALYSIS")
            lines.append("-" * 40)
            d = self.data['drawdown_analysis']
            lines.append(f"{'Number of Drawdowns:':<25} {d.get('num_drawdowns', 0):>15}")
            lines.append(f"{'Average Drawdown:':<25} {d.get('avg_drawdown', 0)*100:>15.2f}%")
            lines.append(f"{'Average Duration:':<25} {d.get('avg_duration', 0):>15.1f} days")

            if 'top_5_drawdowns' in d and d['top_5_drawdowns']:
                lines.append("\nTop 5 Drawdowns:")
                for i, dd in enumerate(d['top_5_drawdowns'], 1):
                    lines.append(f"  {i}. {dd['depth']*100:.2f}% ({dd['duration']} days)")

        # Monthly Returns
        if 'monthly_returns' in self.data and self.data['monthly_returns']:
            lines.append("\n## MONTHLY RETURNS (%)")
            lines.append("-" * 40)

            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

            # Header
            header = f"{'Year':<8}" + "".join(f"{m:>7}" for m in months) + f"{'Total':>8}"
            lines.append(header)
            lines.append("-" * len(header))

            # Data rows
            for year, data in sorted(self.data['monthly_returns'].items()):
                row = f"{year:<8}"
                year_total = 0
                for month in months:
                    val = data.get(month, 0)
                    if val != 0:
                        year_total = (1 + year_total) * (1 + val) - 1
                    row += f"{val*100:>7.1f}" if val else f"{'---':>7}"
                row += f"{year_total*100:>8.1f}"
                lines.append(row)

        lines.append("\n" + "=" * 70)

        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        """
        Generate JSON report.

        Args:
            indent: JSON indentation

        Returns:
            JSON string
        """
        # Convert any non-serializable objects
        def serialize(obj):
            if isinstance(obj, (datetime,)):
                return obj.isoformat()
            elif hasattr(obj, '__dict__'):
                return obj.__dict__
            return str(obj)

        return json.dumps(self.data, indent=indent, default=serialize)

    def to_html(self) -> str:
        """
        Generate HTML report.

        Returns:
            HTML string
        """
        html = []
        html.append("<!DOCTYPE html>")
        html.append("<html><head>")
        html.append("<title>Backtest Report</title>")
        html.append("<style>")
        html.append("""
            body { font-family: Arial, sans-serif; margin: 20px; }
            h1, h2 { color: #333; }
            table { border-collapse: collapse; margin: 10px 0; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: right; }
            th { background-color: #4CAF50; color: white; }
            tr:nth-child(even) { background-color: #f2f2f2; }
            .positive { color: green; }
            .negative { color: red; }
            .metric-name { text-align: left; }
        """)
        html.append("</style></head><body>")

        html.append("<h1>Backtest Performance Report</h1>")
        html.append(f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>")

        # Summary Table
        if 'summary' in self.data:
            html.append("<h2>Summary</h2>")
            html.append("<table>")
            s = self.data['summary']
            for key, value in s.items():
                formatted = f"${value:,.2f}" if 'capital' in key or 'value' in key else value
                if isinstance(value, float) and 'pct' in key:
                    formatted = f"{value:.2f}%"
                html.append(f"<tr><td class='metric-name'>{key}</td><td>{formatted}</td></tr>")
            html.append("</table>")

        # Risk Metrics Table
        if 'risk_metrics' in self.data:
            html.append("<h2>Risk Metrics</h2>")
            html.append("<table>")
            for key, value in self.data['risk_metrics'].items():
                if isinstance(value, float):
                    if 'ratio' in key.lower():
                        formatted = f"{value:.3f}"
                    elif 'drawdown' in key.lower() or 'var' in key.lower() or 'volatility' in key.lower():
                        formatted = f"{value*100:.2f}%"
                    else:
                        formatted = f"{value:.4f}"
                else:
                    formatted = str(value)
                html.append(f"<tr><td class='metric-name'>{key}</td><td>{formatted}</td></tr>")
            html.append("</table>")

        html.append("</body></html>")
        return "\n".join(html)

    def save(
        self,
        filepath: str,
        format: str = 'auto'
    ) -> None:
        """
        Save report to file.

        Args:
            filepath: Output file path
            format: 'text', 'json', 'html', or 'auto' (detect from extension)
        """
        path = Path(filepath)

        if format == 'auto':
            ext = path.suffix.lower()
            format = {'.txt': 'text', '.json': 'json', '.html': 'html'}.get(ext, 'text')

        if format == 'json':
            content = self.to_json()
        elif format == 'html':
            content = self.to_html()
        else:
            content = self.to_text()

        path.write_text(content)
        print(f"Report saved to {filepath}")

    def to_dataframe(self) -> Dict[str, pd.DataFrame]:
        """
        Convert report sections to DataFrames.

        Returns:
            Dictionary of DataFrames for each section
        """
        dfs = {}

        if 'summary' in self.data:
            dfs['summary'] = pd.DataFrame([self.data['summary']]).T
            dfs['summary'].columns = ['Value']

        if 'risk_metrics' in self.data:
            dfs['risk_metrics'] = pd.DataFrame([self.data['risk_metrics']]).T
            dfs['risk_metrics'].columns = ['Value']

        if 'trade_analysis' in self.data:
            dfs['trade_analysis'] = pd.DataFrame([self.data['trade_analysis']]).T
            dfs['trade_analysis'].columns = ['Value']

        return dfs
