package elevenlabs

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/labstack/echo/v4"
	"github.com/mudler/LocalAI/core/backend"
	"github.com/mudler/LocalAI/core/config"
	"github.com/mudler/LocalAI/core/http/auth"
	"github.com/mudler/LocalAI/core/http/middleware"
	"github.com/mudler/LocalAI/core/schema"
	"github.com/mudler/LocalAI/pkg/audio"
	"github.com/mudler/LocalAI/pkg/model"
	"github.com/mudler/xlog"
	"gorm.io/gorm"
)

const (
	maxSourceAudioBytes = 50 * 1024 * 1024 // 50 MiB decoded limit
	// Reject oversized base64 strings before allocating the decode buffer
	// while leaving headroom for optional line breaks in standard base64.
	maxSourceAudioEncodedLen = ((maxSourceAudioBytes+2)/3)*4 + 1024*1024
)

func detectAudioExtension(data []byte) string {
	switch {
	case bytes.HasPrefix(data, []byte("RIFF")):
		return ".wav"
	case bytes.HasPrefix(data, []byte("fLaC")):
		return ".flac"
	case bytes.HasPrefix(data, []byte("OggS")):
		return ".ogg"
	case bytes.HasPrefix(data, []byte("ID3")),
		len(data) >= 2 && data[0] == 0xFF && (data[1] == 0xFB || data[1] == 0xF3 || data[1] == 0xF2):
		return ".mp3"
	default:
		return ".wav"
	}
}

func decodeSourceAudio(raw string) ([]byte, string, error) {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(strings.ToLower(s), "data:") {
		comma := strings.IndexByte(s, ',')
		if comma < 0 {
			return nil, "", fmt.Errorf("invalid source_audio data URI: missing comma separator")
		}
		header := strings.ToLower(strings.TrimSpace(s[:comma]))
		if !strings.HasSuffix(header, ";base64") {
			return nil, "", fmt.Errorf("invalid source_audio data URI: expected base64 encoding")
		}
		s = strings.TrimSpace(s[comma+1:])
	}
	if s == "" {
		return nil, "", fmt.Errorf("source_audio must not be empty")
	}
	if len(s) > maxSourceAudioEncodedLen {
		return nil, "", fmt.Errorf("source_audio exceeds maximum decoded size of %d bytes", maxSourceAudioBytes)
	}
	data, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, "", fmt.Errorf("invalid source_audio base64: %w", err)
	}
	if len(data) == 0 {
		return nil, "", fmt.Errorf("source_audio must not be empty")
	}
	if len(data) > maxSourceAudioBytes {
		return nil, "", fmt.Errorf("source_audio exceeds maximum decoded size of %d bytes", maxSourceAudioBytes)
	}
	return data, detectAudioExtension(data), nil
}

// SoundGenerationEndpoint is the ElevenLabs SoundGeneration endpoint https://elevenlabs.io/docs/api-reference/sound-generation
// @Summary Generates audio from the input text.
// @Tags audio
// @Param request body schema.ElevenLabsSoundGenerationRequest true "query params"
// @Success 200 {string} binary	 "Response"
// @Router /v1/sound-generation [post]
func SoundGenerationEndpoint(cl *config.ModelConfigLoader, ml *model.ModelLoader, appConfig *config.ApplicationConfig, authDB *gorm.DB) echo.HandlerFunc {
	return func(c echo.Context) error {

		input, ok := c.Get(middleware.CONTEXT_LOCALS_KEY_LOCALAI_REQUEST).(*schema.ElevenLabsSoundGenerationRequest)
		if !ok || input.ModelID == "" {
			return echo.ErrBadRequest
		}

		cfg, ok := c.Get(middleware.CONTEXT_LOCALS_KEY_MODEL_CONFIG).(*config.ModelConfig)
		if !ok || cfg == nil {
			return echo.ErrBadRequest
		}

		if user := auth.GetUser(c); authDB != nil && user != nil && user.Role != auth.RoleAdmin {
			perm, err := auth.GetCachedUserPermissions(c, authDB, user.ID)
			if err != nil {
				return c.JSON(http.StatusInternalServerError, schema.ErrorResponse{Error: &schema.APIError{
					Message: "failed to check permissions", Code: http.StatusInternalServerError, Type: "server_error",
				}})
			}
			models := []string{cfg.Name}
			if input.ExpansionModel != nil {
				models = append(models, *input.ExpansionModel)
			}
			for _, name := range models {
				if perm.AllowedModels.Enabled && !slices.Contains(perm.AllowedModels.Models, name) {
					return c.JSON(http.StatusForbidden, schema.ErrorResponse{Error: &schema.APIError{
						Message: "access denied to model: " + name, Code: http.StatusForbidden, Type: "authorization_error",
					}})
				}
			}
		}

		var (
			srcBytes []byte
			srcExt   string
		)
		if input.SourceAudio != "" {
			var err error
			srcBytes, srcExt, err = decodeSourceAudio(input.SourceAudio)
			if err != nil {
				return echo.NewHTTPError(http.StatusBadRequest, err.Error()).SetInternal(err)
			}
		}

		expandedInput, err := backend.ExpandSoundRequest(c.Request().Context(), *input, cl, ml, appConfig)
		if err != nil {
			return echo.NewHTTPError(400, err.Error()).SetInternal(err)
		}
		input = &expandedInput

		var sourceFile *string
		if len(srcBytes) > 0 {
			audioDir := filepath.Join(appConfig.GeneratedContentDir, "audio")
			if err := os.MkdirAll(audioDir, 0750); err != nil {
				return echo.NewHTTPError(http.StatusInternalServerError, fmt.Sprintf("failed creating audio directory: %v", err)).SetInternal(err)
			}
			tmpFile, err := os.CreateTemp(audioDir, "soundgen-src-*"+srcExt)
			if err != nil {
				return echo.NewHTTPError(http.StatusInternalServerError, fmt.Sprintf("failed creating temporary source audio file: %v", err)).SetInternal(err)
			}
			tmpPath := tmpFile.Name()
			if absPath, absErr := filepath.Abs(tmpPath); absErr == nil {
				tmpPath = absPath
			}
			defer os.Remove(tmpPath)
			if _, err := tmpFile.Write(srcBytes); err != nil {
				_ = tmpFile.Close()
				return echo.NewHTTPError(http.StatusInternalServerError, fmt.Sprintf("failed writing temporary source audio file: %v", err)).SetInternal(err)
			}
			if err := tmpFile.Close(); err != nil {
				return echo.NewHTTPError(http.StatusInternalServerError, fmt.Sprintf("failed closing temporary source audio file: %v", err)).SetInternal(err)
			}
			srcBytes = nil
			sourceFile = &tmpPath
		}

		xlog.Debug("Sound Generation Request about to be sent to backend", "modelFile", "modelFile", "backend", cfg.Backend)

		language := input.Language
		if language == "" {
			language = input.VocalLanguage
		}
		var bpm *int32
		if input.BPM != nil {
			b := int32(*input.BPM)
			bpm = &b
		}
		filePath, _, err := backend.SoundGeneration(
			c.Request().Context(),
			input.Text, input.Duration, input.Temperature, input.DoSample,
			sourceFile, nil,
			input.Think, input.Caption, input.Lyrics, bpm, input.Keyscale,
			language, input.Timesignature,
			input.Instrumental, input.Params,
			ml, appConfig, *cfg, input.ExpansionModel != nil)
		if err != nil {
			return err
		}

		filePath, contentType := audio.NormalizeAudioFile(filePath)
		if contentType != "" {
			c.Response().Header().Set("Content-Type", contentType)
		}
		return c.Attachment(filePath, filepath.Base(filePath))
	}
}
