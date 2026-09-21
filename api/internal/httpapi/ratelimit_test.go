package httpapi

import (
	"testing"
	"time"
)

func TestLimiterRefillsOverTime(t *testing.T) {
	now := time.Now()
	limiter := NewLimiter(2, 60) // two in a burst, one per second
	limiter.now = func() time.Time { return now }

	for i := 0; i < 2; i++ {
		if allowed, _ := limiter.Allow("a"); !allowed {
			t.Fatalf("request %d refused inside the burst", i)
		}
	}

	allowed, retryAfter := limiter.Allow("a")
	if allowed {
		t.Fatal("third request allowed with an empty bucket")
	}
	if retryAfter <= 0 {
		t.Errorf("retryAfter = %v, want a positive wait", retryAfter)
	}

	now = now.Add(2 * time.Second)
	if allowed, _ := limiter.Allow("a"); !allowed {
		t.Error("request refused after the bucket should have refilled")
	}
}

func TestLimiterKeysAreIndependent(t *testing.T) {
	limiter := NewLimiter(1, 1)
	if allowed, _ := limiter.Allow("a"); !allowed {
		t.Fatal("first key refused")
	}
	if allowed, _ := limiter.Allow("b"); !allowed {
		t.Error("a different key was refused because of the first one")
	}
}
