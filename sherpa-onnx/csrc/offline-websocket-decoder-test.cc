// sherpa-onnx/csrc/offline-websocket-decoder-test.cc
//
// Copyright (c)  2027  Xiaomi Corporation

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <utility>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-websocket-server-impl.h"

namespace sherpa_onnx {
namespace {

using StreamQueue = std::deque<std::pair<connection_hdl, ConnectionDataPtr>>;
using ActiveMap = std::map<connection_hdl, ConnectionDataPtr,
                           std::owner_less<connection_hdl>>;

std::shared_ptr<int32_t> MakeConn() { return std::make_shared<int32_t>(0); }

std::weak_ptr<ConnectionData> Enqueue(StreamQueue *streams, connection_hdl hdl,
                                      int32_t id) {
  auto d = std::make_shared<ConnectionData>();
  d->sample_rate = id;
  std::weak_ptr<ConnectionData> weak = d;
  streams->emplace_back(hdl, std::move(d));
  return weak;
}

std::function<bool(connection_hdl)> MakeChecker(const ActiveMap &active) {
  return [&active](connection_hdl hdl) { return active.count(hdl) != 0; };
}

TEST(OfflineWebsocketDecoder, DropsDisconnectedAndPreservesFifoOrder) {
  auto dead1 = MakeConn(), dead2 = MakeConn(), dead3 = MakeConn();
  auto live1 = MakeConn(), live2 = MakeConn(), live3 = MakeConn();
  ActiveMap active{{live1, nullptr}, {live2, nullptr}, {live3, nullptr}};

  StreamQueue streams;
  auto w1 = Enqueue(&streams, dead1, 1);
  auto w2 = Enqueue(&streams, dead2, 2);
  Enqueue(&streams, live1, 3);
  auto w3 = Enqueue(&streams, dead3, 4);
  Enqueue(&streams, live2, 5);
  Enqueue(&streams, live3, 6);

  auto batch1 = PopActiveStreams(&streams, 2, MakeChecker(active));
  ASSERT_EQ(batch1.size(), 2u);
  EXPECT_EQ(batch1[0].second->sample_rate, 3);
  EXPECT_EQ(batch1[1].second->sample_rate, 5);
  EXPECT_TRUE(w1.expired() && w2.expired() && w3.expired());
  ASSERT_EQ(streams.size(), 1u);
  EXPECT_EQ(streams.front().second->sample_rate, 6);
  auto batch2 = PopActiveStreams(&streams, 2, MakeChecker(active));
  ASSERT_EQ(batch2.size(), 1u);
  EXPECT_EQ(batch2[0].second->sample_rate, 6);
  EXPECT_TRUE(streams.empty());
}

TEST(OfflineWebsocketDecoder, AllDisconnectedReturnsEmptyAndFreesData) {
  auto dead1 = MakeConn(), dead2 = MakeConn();
  StreamQueue streams;
  auto w1 = Enqueue(&streams, dead1, 1);
  auto w2 = Enqueue(&streams, dead2, 2);

  ActiveMap empty;
  auto batch = PopActiveStreams(&streams, 5, MakeChecker(empty));
  EXPECT_TRUE(batch.empty());
  EXPECT_TRUE(streams.empty());
  EXPECT_TRUE(w1.expired() && w2.expired());
}

TEST(OfflineWebsocketDecoder, ExpiredHandlesWithOwnerLessMap) {
  ActiveMap active;
  StreamQueue streams;
  auto old_owner = MakeConn();
  connection_hdl old_hdl = old_owner;
  active.emplace(old_hdl, nullptr);
  auto old_weak = Enqueue(&streams, old_hdl, 1);

  active.erase(old_hdl);
  old_owner.reset();
  ASSERT_TRUE(old_hdl.expired());
  auto new_owner = MakeConn();
  active.emplace(new_owner, nullptr);
  Enqueue(&streams, new_owner, 2);
  auto batch = PopActiveStreams(&streams, 4, MakeChecker(active));
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_EQ(batch[0].second->sample_rate, 2);
  EXPECT_TRUE(old_weak.expired());
  EXPECT_TRUE(streams.empty());
}

TEST(OfflineWebsocketDecoder, DropsMultipleQueuedRecordingsFromSameClient) {
  auto dead = MakeConn(), live = MakeConn();
  ActiveMap active{{live, nullptr}};
  StreamQueue streams;
  auto w1 = Enqueue(&streams, dead, 1);
  auto w2 = Enqueue(&streams, dead, 2);
  Enqueue(&streams, live, 3);

  auto batch = PopActiveStreams(&streams, 5, MakeChecker(active));
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_EQ(batch[0].second->sample_rate, 3);
  EXPECT_TRUE(w1.expired() && w2.expired());
  EXPECT_TRUE(streams.empty());
}

}  // namespace
}  // namespace sherpa_onnx
