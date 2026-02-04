#pragma once

/**
 * @file orderbook.hpp
 * @brief High-performance order book implementation for backtesting.
 *
 * Provides realistic market simulation with:
 * - Full limit order book with price levels
 * - Market/limit order matching
 * - Market impact estimation
 * - FIFO order matching within price levels
 */

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace backtester {

/**
 * @brief Represents a single order in the book.
 */
struct Order {
    uint64_t order_id;
    double price;
    int64_t quantity;
    int64_t remaining;
    bool is_buy;
    int64_t timestamp_ns;

    Order(uint64_t id, double p, int64_t qty, bool buy, int64_t ts)
        : order_id(id),
          price(p),
          quantity(qty),
          remaining(qty),
          is_buy(buy),
          timestamp_ns(ts) {}
};

/**
 * @brief Represents a fill (execution) of an order.
 */
struct Fill {
    uint64_t order_id;
    double fill_price;
    int64_t fill_quantity;
    double commission;
    double slippage;
    bool is_partial;

    Fill(uint64_t id, double price, int64_t qty, bool partial = false)
        : order_id(id),
          fill_price(price),
          fill_quantity(qty),
          commission(0.0),
          slippage(0.0),
          is_partial(partial) {}
};

/**
 * @brief A single price level in the order book.
 *
 * Maintains orders at a given price in FIFO order.
 */
class PriceLevel {
   public:
    explicit PriceLevel(double price) : price_(price), total_quantity_(0) {}

    /**
     * @brief Add an order to this price level.
     */
    void add_order(const Order& order) {
        orders_.push_back(order);
        total_quantity_ += order.remaining;
    }

    /**
     * @brief Match against this level, filling up to quantity.
     * @return Fill if matched, nullopt otherwise
     */
    std::optional<Fill> match(int64_t quantity, uint64_t taker_order_id) {
        if (orders_.empty() || quantity <= 0) {
            return std::nullopt;
        }

        Order& first_order = orders_.front();
        int64_t fill_qty = std::min(quantity, first_order.remaining);

        Fill fill(taker_order_id, first_order.price, fill_qty,
                  fill_qty < quantity);

        first_order.remaining -= fill_qty;
        total_quantity_ -= fill_qty;

        if (first_order.remaining <= 0) {
            orders_.pop_front();
        }

        return fill;
    }

    /**
     * @brief Cancel an order at this level.
     * @return true if order was found and cancelled
     */
    bool cancel_order(uint64_t order_id) {
        for (auto it = orders_.begin(); it != orders_.end(); ++it) {
            if (it->order_id == order_id) {
                total_quantity_ -= it->remaining;
                orders_.erase(it);
                return true;
            }
        }
        return false;
    }

    double get_price() const { return price_; }
    int64_t get_total_quantity() const { return total_quantity_; }
    bool is_empty() const { return orders_.empty(); }
    size_t order_count() const { return orders_.size(); }

   private:
    double price_;
    std::deque<Order> orders_;  // FIFO queue
    int64_t total_quantity_;
};

/**
 * @brief Full order book for a single symbol.
 *
 * Maintains bid and ask sides with efficient matching.
 */
class OrderBook {
   public:
    /**
     * @brief Construct an order book.
     * @param symbol Trading symbol
     * @param tick_size Minimum price increment
     */
    explicit OrderBook(const std::string& symbol, double tick_size = 0.01)
        : symbol_(symbol), tick_size_(tick_size), next_order_id_(1) {}

    // ==================== Order Book Updates ====================

    /**
     * @brief Set bid level from market data.
     */
    void set_bid(double price, int64_t quantity) {
        if (quantity <= 0) {
            bids_.erase(price);
            return;
        }

        auto it = bids_.find(price);
        if (it == bids_.end()) {
            bids_.emplace(price, PriceLevel(price));
            it = bids_.find(price);
        }

        // Replace with a synthetic order representing the level
        it->second = PriceLevel(price);
        Order order(0, price, quantity, true, 0);
        it->second.add_order(order);
    }

    /**
     * @brief Set ask level from market data.
     */
    void set_ask(double price, int64_t quantity) {
        if (quantity <= 0) {
            asks_.erase(price);
            return;
        }

        auto it = asks_.find(price);
        if (it == asks_.end()) {
            asks_.emplace(price, PriceLevel(price));
            it = asks_.find(price);
        }

        it->second = PriceLevel(price);
        Order order(0, price, quantity, false, 0);
        it->second.add_order(order);
    }

    /**
     * @brief Clear a specific price level.
     */
    void clear_level(double price, bool is_bid) {
        if (is_bid) {
            bids_.erase(price);
        } else {
            asks_.erase(price);
        }
    }

    // ==================== Order Submission ====================

    /**
     * @brief Submit a market order.
     * @return Vector of fills
     */
    std::vector<Fill> submit_market_order(uint64_t order_id, bool is_buy,
                                          int64_t quantity) {
        return match_against_book(order_id, is_buy, quantity, std::nullopt);
    }

    /**
     * @brief Submit a limit order.
     * @return Vector of immediate fills (may be empty for resting orders)
     */
    std::vector<Fill> submit_limit_order(uint64_t order_id, bool is_buy,
                                         int64_t quantity, double price) {
        // First try to match against opposite side
        auto fills = match_against_book(order_id, is_buy, quantity,
                                        std::make_optional(price));

        // Calculate remaining quantity
        int64_t filled = 0;
        for (const auto& fill : fills) {
            filled += fill.fill_quantity;
        }
        int64_t remaining = quantity - filled;

        // Add remaining to book if any
        if (remaining > 0) {
            add_to_book(order_id, is_buy, remaining, price);
        }

        return fills;
    }

    /**
     * @brief Cancel an order.
     * @return true if order was found and cancelled
     */
    bool cancel_order(uint64_t order_id) {
        // Search bids
        for (auto& [price, level] : bids_) {
            if (level.cancel_order(order_id)) {
                if (level.is_empty()) {
                    bids_.erase(price);
                }
                return true;
            }
        }

        // Search asks
        for (auto& [price, level] : asks_) {
            if (level.cancel_order(order_id)) {
                if (level.is_empty()) {
                    asks_.erase(price);
                }
                return true;
            }
        }

        return false;
    }

    // ==================== Market Data ====================

    /**
     * @brief Get best bid price.
     */
    std::optional<double> best_bid() const {
        if (bids_.empty()) return std::nullopt;
        return bids_.begin()->first;
    }

    /**
     * @brief Get best ask price.
     */
    std::optional<double> best_ask() const {
        if (asks_.empty()) return std::nullopt;
        return asks_.begin()->first;
    }

    /**
     * @brief Get mid price.
     */
    std::optional<double> mid_price() const {
        auto bb = best_bid();
        auto ba = best_ask();
        if (!bb || !ba) return std::nullopt;
        return (*bb + *ba) / 2.0;
    }

    /**
     * @brief Get bid-ask spread.
     */
    std::optional<double> spread() const {
        auto bb = best_bid();
        auto ba = best_ask();
        if (!bb || !ba) return std::nullopt;
        return *ba - *bb;
    }

    /**
     * @brief Get bid depth at top N levels.
     */
    std::vector<std::pair<double, int64_t>> get_bid_depth(size_t levels = 5) const {
        std::vector<std::pair<double, int64_t>> result;
        auto it = bids_.begin();

        for (size_t i = 0; i < levels && it != bids_.end(); ++i, ++it) {
            result.emplace_back(it->first, it->second.get_total_quantity());
        }

        return result;
    }

    /**
     * @brief Get ask depth at top N levels.
     */
    std::vector<std::pair<double, int64_t>> get_ask_depth(size_t levels = 5) const {
        std::vector<std::pair<double, int64_t>> result;
        auto it = asks_.begin();

        for (size_t i = 0; i < levels && it != asks_.end(); ++i, ++it) {
            result.emplace_back(it->first, it->second.get_total_quantity());
        }

        return result;
    }

    /**
     * @brief Estimate market impact for a given order size.
     *
     * Calculates the expected average fill price relative to the best price.
     *
     * @return Impact as percentage (e.g., 0.001 = 0.1%)
     */
    double estimate_market_impact(bool is_buy, int64_t quantity) const {
        if (quantity <= 0) return 0.0;

        const auto& levels = is_buy ? asks_ : bids_;
        if (levels.empty()) return 0.0;

        double reference_price =
            is_buy ? levels.begin()->first : bids_.begin()->first;
        double total_cost = 0.0;
        int64_t remaining = quantity;

        for (const auto& [price, level] : levels) {
            if (remaining <= 0) break;

            int64_t available = level.get_total_quantity();
            int64_t fill_qty = std::min(remaining, available);

            total_cost += fill_qty * price;
            remaining -= fill_qty;
        }

        if (remaining > 0) {
            // Not enough liquidity - estimate based on last level
            double last_price = levels.rbegin()->first;
            double estimated_price = last_price * (is_buy ? 1.01 : 0.99);
            total_cost += remaining * estimated_price;
        }

        double avg_price = total_cost / quantity;
        return (avg_price - reference_price) / reference_price;
    }

    // ==================== Accessors ====================

    const std::string& symbol() const { return symbol_; }
    double tick_size() const { return tick_size_; }

    size_t bid_levels() const { return bids_.size(); }
    size_t ask_levels() const { return asks_.size(); }

    int64_t total_bid_quantity() const {
        int64_t total = 0;
        for (const auto& [_, level] : bids_) {
            total += level.get_total_quantity();
        }
        return total;
    }

    int64_t total_ask_quantity() const {
        int64_t total = 0;
        for (const auto& [_, level] : asks_) {
            total += level.get_total_quantity();
        }
        return total;
    }

   private:
    /**
     * @brief Match order against opposite side of book.
     */
    std::vector<Fill> match_against_book(uint64_t order_id, bool is_buy,
                                         int64_t quantity,
                                         std::optional<double> limit_price) {
        std::vector<Fill> fills;
        auto& opposite_side = is_buy ? asks_ : bids_;

        int64_t remaining = quantity;
        std::vector<double> levels_to_remove;

        for (auto& [price, level] : opposite_side) {
            if (remaining <= 0) break;

            // Check limit price constraint
            if (limit_price) {
                if (is_buy && price > *limit_price) break;
                if (!is_buy && price < *limit_price) break;
            }

            // Match against this level
            while (remaining > 0 && !level.is_empty()) {
                auto fill = level.match(remaining, order_id);
                if (fill) {
                    remaining -= fill->fill_quantity;
                    fills.push_back(*fill);
                } else {
                    break;
                }
            }

            if (level.is_empty()) {
                levels_to_remove.push_back(price);
            }
        }

        // Clean up empty levels
        for (double price : levels_to_remove) {
            opposite_side.erase(price);
        }

        return fills;
    }

    /**
     * @brief Add order to book (for unfilled limit orders).
     */
    void add_to_book(uint64_t order_id, bool is_buy, int64_t quantity,
                     double price) {
        auto& side = is_buy ? bids_ : asks_;

        auto it = side.find(price);
        if (it == side.end()) {
            side.emplace(price, PriceLevel(price));
            it = side.find(price);
        }

        Order order(order_id, price, quantity, is_buy, 0);
        it->second.add_order(order);
    }

    std::string symbol_;
    double tick_size_;
    uint64_t next_order_id_;

    // Bids: descending order (highest first)
    std::map<double, PriceLevel, std::greater<double>> bids_;

    // Asks: ascending order (lowest first)
    std::map<double, PriceLevel> asks_;
};

}  // namespace backtester
