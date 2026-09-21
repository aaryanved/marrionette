// Command server runs the benchmark API.
package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/aaryanved/marionette/api/internal/httpapi"
	"github.com/aaryanved/marionette/api/internal/store"
)

func main() {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	slog.SetDefault(logger)

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	backend, err := openStore(ctx, logger)
	if err != nil {
		logger.Error("opening store", "error", err)
		os.Exit(1)
	}
	defer backend.Close()

	server := httpapi.New(httpapi.Options{
		Store:    backend,
		Logger:   logger,
		Registry: prometheus.NewRegistry(),
	})

	address := os.Getenv("ADDR")
	if address == "" {
		address = ":8080"
	}

	httpServer := &http.Server{
		Addr:              address,
		Handler:           server.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	go func() {
		logger.Info("listening", "address", address)
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("serving", "error", err)
			stop()
		}
	}()

	<-ctx.Done()
	logger.Info("shutting down")

	shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := httpServer.Shutdown(shutdown); err != nil {
		logger.Error("shutting down", "error", err)
	}
}

// openStore uses Postgres when DATABASE_URL is set and an in-memory store
// otherwise, so a local run and the tests need no database.
func openStore(ctx context.Context, logger *slog.Logger) (store.Store, error) {
	url := os.Getenv("DATABASE_URL")
	if url == "" {
		logger.Warn("DATABASE_URL not set; using in-memory store")
		return store.NewMemory(), nil
	}

	connect, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	return store.OpenPostgres(connect, url)
}
