# hermes-glass Hyprland plugin. Rebuild after every Hyprland update: plugins must match its headers.
CXXFLAGS ?= -O2
CXXFLAGS += -shared -fPIC -std=c++2b -Wall -Wno-unused-parameter
ifeq ($(CXX),g++)
    CXXFLAGS += --no-gnu-unique
endif
DEPS = pixman-1 libdrm hyprland pangocairo libinput libudev wayland-server xkbcommon

all: hermes-glass.so

shaders.inc: glass.frag blur.frag quad.vert
	@{ for f in glass.frag blur.frag quad.vert; do \
	     n=$$(echo $$f | tr 'a-z.' 'A-Z_'); printf 'static const char* %s = R"#(' $$n; cat $$f; printf ')#";\n'; \
	   done; } > $@

HYPR_VERSION = $(shell pkg-config --variable=prefix hyprland)/hyprland/src/version.h

# version.h changes with every Hyprland update, so the plugin rebuilds against the new headers
hermes-glass.so: main.cpp shaders.inc $(HYPR_VERSION)
	$(CXX) $(CXXFLAGS) main.cpp -o $@ `pkg-config --cflags $(DEPS)`

clean:
	rm -f hermes-glass.so shaders.inc

.PHONY: all clean
