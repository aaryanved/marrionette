package httpapi

import (
	"sync"
	"time"
)

// Limiter is a token bucket per key, with the buckets swept periodically so
// the map cannot grow without bound.
//
// The point is not to stop a determined abuser — this endpoint stores
// anonymous floating point numbers — but to make sure a loop in somebody's
// script cannot fill the table, and to give the client something honest to
// show: a cooldown, rather than a request that appears to succeed and is
// quietly dropped.
type Limiter struct {
	mu       sync.Mutex
	buckets  map[string]*bucket
	capacity float64
	refill   float64
	ttl      time.Duration
	now      func() time.Time
}

type bucket struct {
	tokens   float64
	lastSeen time.Time
}

// NewLimiter allows `capacity` requests in a burst, refilling at
// `perMinute` per minute.
func NewLimiter(capacity int, perMinute float64) *Limiter {
	return &Limiter{
		buckets:  map[string]*bucket{},
		capacity: float64(capacity),
		refill:   perMinute / 60.0,
		ttl:      15 * time.Minute,
		now:      time.Now,
	}
}

// Allow reports whether `key` may proceed, and how long until it may if not.
func (l *Limiter) Allow(key string) (bool, time.Duration) {
	l.mu.Lock()
	defer l.mu.Unlock()

	now := l.now()
	entry, ok := l.buckets[key]
	if !ok {
		entry = &bucket{tokens: l.capacity, lastSeen: now}
		l.buckets[key] = entry
	}

	elapsed := now.Sub(entry.lastSeen).Seconds()
	entry.tokens = min(l.capacity, entry.tokens+elapsed*l.refill)
	entry.lastSeen = now

	if entry.tokens < 1 {
		missing := 1 - entry.tokens
		return false, time.Duration(missing/l.refill) * time.Second
	}

	entry.tokens--
	l.sweep(now)
	return true, 0
}

// sweep drops buckets nobody has touched recently. Called under the lock.
func (l *Limiter) sweep(now time.Time) {
	if len(l.buckets) < 1024 {
		return
	}
	for key, entry := range l.buckets {
		if now.Sub(entry.lastSeen) > l.ttl {
			delete(l.buckets, key)
		}
	}
}

func min(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
