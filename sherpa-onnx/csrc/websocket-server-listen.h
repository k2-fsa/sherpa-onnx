// sherpa-onnx/csrc/websocket-server-listen.h
//
// Listening setup shared by the offline and online websocket servers.

#ifndef SHERPA_ONNX_CSRC_WEBSOCKET_SERVER_LISTEN_H_
#define SHERPA_ONNX_CSRC_WEBSOCKET_SERVER_LISTEN_H_

#include <cstdint>
#include <cstdlib>
#include <string>
#include <system_error>

#include "asio.hpp"  // NOLINT
#include "sherpa-onnx/csrc/macros.h"
#include "websocketpp/common/connection_hdl.hpp"

namespace sherpa_onnx {

// The address the servers listen on unless --host says otherwise. It
// accepts connections from any machine, as the servers always have.
inline constexpr const char *kDefaultWebsocketHost = "0.0.0.0";

// Browsers send an Origin header with every websocket handshake, so any web
// page the user opens can reach a server on the loopback address. Native
// clients send none. With --reject-browser-connections, a handshake that
// carries one is refused.
template <typename Server>
void RejectBrowserHandshakes(Server *server) {
  server->set_validate_handler([server](websocketpp::connection_hdl hdl) {
    auto con = server->get_con_from_hdl(hdl);
    return con->get_request_header("Origin").empty() &&
           con->get_request_header("Sec-WebSocket-Origin").empty();
  });
}

// Listens on `host`:`port`. On Windows the port is taken exclusively
// (SO_EXCLUSIVEADDRUSE, no SO_REUSEADDR), so no other socket can bind the
// same port beside it and take its connections.
template <typename Server>
void ListenOnHost(Server *server, const std::string &host, uint16_t port) {
  asio::error_code ec;
  asio::ip::address address = asio::ip::make_address(host, ec);
  if (ec) {
    SHERPA_ONNX_LOGE("Invalid --host '%s': %s", host.c_str(),
                     ec.message().c_str());
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

#if defined(_WIN32)
  server->set_reuse_addr(false);
  server->set_tcp_pre_bind_handler(
      [](typename Server::transport_type::acceptor_ptr acceptor)
          -> websocketpp::lib::error_code {
        BOOL exclusive = TRUE;
        if (setsockopt(acceptor->native_handle(), SOL_SOCKET,
                       SO_EXCLUSIVEADDRUSE,
                       reinterpret_cast<const char *>(&exclusive),
                       sizeof(exclusive)) != 0) {
          return std::error_code(WSAGetLastError(), std::system_category());
        }
        return websocketpp::lib::error_code();
      });
#else
  server->set_reuse_addr(true);
#endif

  server->listen(asio::ip::tcp::endpoint(address, port));
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_WEBSOCKET_SERVER_LISTEN_H_
