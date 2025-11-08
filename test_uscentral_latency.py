import asyncio
import time
import os
from livekit import rtc, api
from dotenv import load_dotenv

load_dotenv()

async def test_uscentral_latency():
    """Test latency with US-CENTRAL1 optimized agent"""
    
    print("=" * 70)
    print("🎯 US-CENTRAL1 Latency Test")
    print("=" * 70)
    print(f"Target Region: us-central1 (Iowa)")
    print(f"LiveKit URL: {os.getenv('LIVEKIT_URL')}")
    print(f"Expected Latency: 600-1000ms")
    print("=" * 70)
    
    # Create room
    lk_api = api.LiveKitAPI()
    
    room_name = f"uscentral-test-{int(time.time())}"
    token = api.AccessToken(
        os.getenv("LIVEKIT_API_KEY"),
        os.getenv("LIVEKIT_API_SECRET")
    ).with_identity("latency-tester").with_grants(
        api.VideoGrants(room_join=True, room=room_name)
    ).to_jwt()
    
    room = rtc.Room()
    
    # Track metrics
    metrics = {
        "agent_join_time": None,
        "first_audio_time": None,
        "response_latencies": []
    }
    
    @room.on("participant_connected")
    def on_participant(participant: rtc.RemoteParticipant):
        if "agent" in participant.identity.lower():
            metrics["agent_join_time"] = time.time()
            print(f"✅ Agent joined at {metrics['agent_join_time']:.2f}s")
    
    @room.on("track_subscribed")
    def on_track(track: rtc.Track, *_):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            if not metrics["first_audio_time"]:
                metrics["first_audio_time"] = time.time()
                print(f"🔊 First audio at {metrics['first_audio_time']:.2f}s")
    
    # Connect
    connect_start = time.time()
    await room.connect(os.getenv("LIVEKIT_URL"), token)
    connect_time = (time.time() - connect_start) * 1000
    
    print(f"\n✅ Connected to room: {room_name}")
    print(f"📊 Connection latency: {connect_time:.2f}ms")
    
    # Wait for agent
    print("\n⏳ Waiting for agent...")
    await asyncio.sleep(8)
    
    if metrics["agent_join_time"]:
        agent_latency = (metrics["agent_join_time"] - connect_start) * 1000
        print(f"📊 Agent join latency: {agent_latency:.2f}ms")
    
    if metrics["first_audio_time"]:
        audio_latency = (metrics["first_audio_time"] - connect_start) * 1000
        print(f"📊 First audio latency: {audio_latency:.2f}ms")
    
    print("\n" + "=" * 70)
    print("✅ Test complete!")
    print("=" * 70)
    
    await room.disconnect()

if __name__ == "__main__":
    asyncio.run(test_uscentral_latency())