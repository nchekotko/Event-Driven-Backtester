/**
 * @file bindings.cpp
 * @brief pybind11 bindings for the C++ order book.
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "orderbook.hpp"

namespace py = pybind11;
using namespace backtester;

PYBIND11_MODULE(_cpp_orderbook, m) {
    m.doc() = "High-performance C++ order book for backtesting";

    // Fill struct
    py::class_<Fill>(m, "Fill",
                     "Represents an order fill (execution)")
        .def(py::init<uint64_t, double, int64_t, bool>(),
             py::arg("order_id"),
             py::arg("fill_price"),
             py::arg("fill_quantity"),
             py::arg("is_partial") = false)
        .def_readonly("order_id", &Fill::order_id,
                      "ID of the order that was filled")
        .def_readonly("fill_price", &Fill::fill_price,
                      "Price at which the order was filled")
        .def_readonly("fill_quantity", &Fill::fill_quantity,
                      "Quantity that was filled")
        .def_readonly("commission", &Fill::commission,
                      "Commission for this fill")
        .def_readonly("slippage", &Fill::slippage,
                      "Slippage for this fill")
        .def_readonly("is_partial", &Fill::is_partial,
                      "Whether this is a partial fill")
        .def("__repr__", [](const Fill& f) {
            return "Fill(order_id=" + std::to_string(f.order_id) +
                   ", price=" + std::to_string(f.fill_price) +
                   ", qty=" + std::to_string(f.fill_quantity) +
                   ", partial=" + (f.is_partial ? "True" : "False") + ")";
        });

    // OrderBook class
    py::class_<OrderBook>(m, "OrderBook",
                          "Full limit order book for a single symbol")
        .def(py::init<const std::string&, double>(),
             py::arg("symbol"),
             py::arg("tick_size") = 0.01,
             "Create an order book for the given symbol")

        // Order book updates
        .def("set_bid", &OrderBook::set_bid,
             py::arg("price"), py::arg("quantity"),
             "Set bid level from market data")
        .def("set_ask", &OrderBook::set_ask,
             py::arg("price"), py::arg("quantity"),
             "Set ask level from market data")
        .def("clear_level", &OrderBook::clear_level,
             py::arg("price"), py::arg("is_bid"),
             "Clear a specific price level")

        // Order submission
        .def("submit_market_order", &OrderBook::submit_market_order,
             py::arg("order_id"), py::arg("is_buy"), py::arg("quantity"),
             "Submit a market order and return fills")
        .def("submit_limit_order", &OrderBook::submit_limit_order,
             py::arg("order_id"), py::arg("is_buy"),
             py::arg("quantity"), py::arg("price"),
             "Submit a limit order and return immediate fills")
        .def("cancel_order", &OrderBook::cancel_order,
             py::arg("order_id"),
             "Cancel an order by ID")

        // Market data
        .def_property_readonly("best_bid", &OrderBook::best_bid,
                               "Best bid price (None if empty)")
        .def_property_readonly("best_ask", &OrderBook::best_ask,
                               "Best ask price (None if empty)")
        .def_property_readonly("mid_price", &OrderBook::mid_price,
                               "Mid price (None if no quotes)")
        .def_property_readonly("spread", &OrderBook::spread,
                               "Bid-ask spread (None if no quotes)")
        .def("get_bid_depth", &OrderBook::get_bid_depth,
             py::arg("levels") = 5,
             "Get bid depth at top N levels")
        .def("get_ask_depth", &OrderBook::get_ask_depth,
             py::arg("levels") = 5,
             "Get ask depth at top N levels")

        // Market impact
        .def("estimate_market_impact", &OrderBook::estimate_market_impact,
             py::arg("is_buy"), py::arg("quantity"),
             "Estimate market impact as percentage")

        // Accessors
        .def_property_readonly("symbol", &OrderBook::symbol,
                               "Trading symbol")
        .def_property_readonly("tick_size", &OrderBook::tick_size,
                               "Minimum price increment")
        .def_property_readonly("bid_levels", &OrderBook::bid_levels,
                               "Number of bid price levels")
        .def_property_readonly("ask_levels", &OrderBook::ask_levels,
                               "Number of ask price levels")
        .def_property_readonly("total_bid_quantity", &OrderBook::total_bid_quantity,
                               "Total quantity on bid side")
        .def_property_readonly("total_ask_quantity", &OrderBook::total_ask_quantity,
                               "Total quantity on ask side")

        .def("__repr__", [](const OrderBook& ob) {
            std::string repr = "OrderBook(symbol='" + ob.symbol() + "'";
            auto bb = ob.best_bid();
            auto ba = ob.best_ask();
            if (bb) repr += ", best_bid=" + std::to_string(*bb);
            if (ba) repr += ", best_ask=" + std::to_string(*ba);
            repr += ")";
            return repr;
        });
}
