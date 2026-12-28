
#pragma once

#include <FEXCore/Core/CoreState.h>

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <tuple>
#include <utility>

namespace HostLayer::ThunkABI {

inline bool AvxRegisterFileState = false;

inline void SetAvxRegisterFile(bool Avx) {
  AvxRegisterFileState = Avx;
}

inline bool AvxRegisterFile() {
  return AvxRegisterFileState;
}

class ArgReader {
public:
  ArgReader(
      const uint64_t* IntArgs,
      const FEXCore::Core::CPUState& State)
      : IntArgs(IntArgs),
        State(State),
        StackBase(
            State.gregs[FEXCore::X86State::REG_RSP] + 8) {}

  template<typename T>
  T Next() {
    static_assert(
        std::is_scalar_v<T> && sizeof(T) <= 8,
        "Only scalar arguments up to 8 bytes are supported");

    uint64_t Raw{};

    if constexpr (std::is_floating_point_v<T>) {
      if (NextSSE < 8) {
        Raw = XmmLow(NextSSE++);
      } else {
        Raw = TakeStack();
      }
    } else {
      Raw = TakeInteger();
    }

    T Value{};
    std::memcpy(&Value, &Raw, sizeof(T));
    return Value;
  }

  void SkipInteger() {
    TakeInteger();
  }

private:
  uint64_t TakeInteger() {
    if (NextInteger < 6) {
      return IntArgs[NextInteger++];
    }

    return TakeStack();
  }

  uint64_t TakeStack() {
    uint64_t Value{};

    std::memcpy(
        &Value,
        reinterpret_cast<const void*>(
            StackBase + 8 * NextStack++),
        sizeof(Value));

    return Value;
  }

  uint64_t XmmLow(unsigned Index) const {
    return AvxRegisterFileState
        ? State.xmm.avx.data[Index][0]
        : State.xmm.sse.data[Index][0];
  }

  const uint64_t* IntArgs;
  const FEXCore::Core::CPUState& State;

  uint64_t StackBase{};

  unsigned NextInteger{};
  unsigned NextSSE{};
  unsigned NextStack{};
};

template<template<typename> class Read, typename PFN>
struct Marshal;

template<template<typename> class Read,
         typename Ret,
         typename... Args>
struct Marshal<Read, Ret (*)(Args...)> {

  static uint64_t Call(void* Fn, ArgReader& R) {
    auto* Host =
        reinterpret_cast<Ret (*)(Args...)>(Fn);

    std::tuple<Args...> Unpacked{
        Read<Args>::From(R)...
    };

    if constexpr (std::is_void_v<Ret>) {
      std::apply(Host, Unpacked);
      return 0;
    } else {
      const Ret Value = std::apply(Host, Unpacked);

      static_assert(
          std::is_scalar_v<Ret> && sizeof(Ret) <= 8,
          "Unsupported Vulkan return type");

      uint64_t Out{};
      std::memcpy(&Out, &Value, sizeof(Value));
      return Out;
    }
  }
};

template<typename T>
struct PassThrough {
  static T From(ArgReader& R) {
    return R.template Next<T>();
  }
};

} // namespace HostLayer::ThunkABI
