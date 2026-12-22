#if defined(OUTPUT_ENABLED)
  #include "utils/param_container.h"

  #include "enums.h"
  #include "global.h"

  #include "utils/formatting.h"
  #include "utils/log.h"

  #include <adios2.h>
  #include <adios2/cxx/KokkosView.h>

  #include <any>
  #include <concepts>
  #include <cstdint>
  #include <exception>
  #include <functional>
  #include <map>
  #include <stdexcept>
  #include <string>
  #include <type_traits>
  #include <typeindex>
  #include <utility>
  #include <vector>

namespace prm {

  // satisfied by the enum classes in enums.h (Coord, FldsBC, PrtlBC, ...)
  template <typename T>
  concept HasToString = requires(const T& t) {
    { t.to_string() } -> std::convertible_to<std::string>;
  };

  // converts a parameter value to the type it is stored as in an ADIOS2 attribute
  template <typename T>
  auto to_attr(const T& var) {
    if constexpr (HasToString<T>) {
      return std::string(var.to_string());
    } else if constexpr (std::is_same_v<T, bool>) {
      return var ? 1 : 0;
    } else if constexpr (std::is_same_v<T, Dimension>) {
      return static_cast<unsigned short>(var);
    } else {
      return var;
    }
  }

  template <typename T>
  using attr_t = decltype(to_attr(std::declval<const T&>()));

  template <typename T>
  void write(adios2::IO& io, const std::string& name, const T& var) {
    io.DefineAttribute(name, to_attr(var));
  }

  template <typename T>
  void write_pair(adios2::IO&            io,
                  const std::string&     name,
                  const std::pair<T, T>& var) {
    const std::vector<attr_t<T>> vec { to_attr(var.first), to_attr(var.second) };
    io.DefineAttribute(name, vec.data(), vec.size());
  }

  template <typename T>
  void write_vec(adios2::IO& io, const std::string& name, const std::vector<T>& var) {
    if constexpr (std::is_same_v<attr_t<T>, T>) {
      io.DefineAttribute(name, var.data(), var.size());
    } else {
      std::vector<attr_t<T>> vec;
      vec.reserve(var.size());
      for (const auto& v : var) {
        vec.push_back(to_attr(v));
      }
      io.DefineAttribute(name, vec.data(), vec.size());
    }
  }

  // flattened as [first0, second0, first1, second1, ...]
  template <typename T>
  void write_vec_pair(adios2::IO&                         io,
                      const std::string&                  name,
                      const std::vector<std::pair<T, T>>& var) {
    std::vector<attr_t<T>> vec;
    vec.reserve(var.size() * 2);
    for (const auto& [first, second] : var) {
      vec.push_back(to_attr(first));
      vec.push_back(to_attr(second));
    }
    io.DefineAttribute(name, vec.data(), vec.size());
  }

  // flattened row by row
  template <typename T>
  void write_vec_vec(adios2::IO&                        io,
                     const std::string&                 name,
                     const std::vector<std::vector<T>>& var) {
    std::vector<attr_t<T>> vec;
    for (const auto& row : var) {
      for (const auto& v : row) {
        vec.push_back(to_attr(v));
      }
    }
    io.DefineAttribute(name, vec.data(), vec.size());
  }

  // one attribute per key: `<name>_<key>`
  template <typename T>
  void write_dict(adios2::IO&                     io,
                  const std::string&              name,
                  const std::map<std::string, T>& var) {
    for (const auto& [key, v] : var) {
      io.DefineAttribute((name + "_").append(key), to_attr(v));
    }
  }

  std::map<std::type_index, std::function<void(adios2::IO&, const std::string&, std::any)>>
    write_functions;

  template <typename T>
  void register_write_function() {
    write_functions[std::type_index(typeid(T))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write(io, name, std::any_cast<T>(a));
      };
  }

  template <typename T>
  void register_write_function_for_pair() {
    write_functions[std::type_index(typeid(std::pair<T, T>))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write_pair(io, name, std::any_cast<std::pair<T, T>>(a));
      };
  }

  template <typename T>
  void register_write_function_for_vector() {
    write_functions[std::type_index(typeid(std::vector<T>))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write_vec(io, name, std::any_cast<std::vector<T>>(a));
      };
  }

  template <typename T>
  void register_write_function_for_vector_of_pair() {
    write_functions[std::type_index(typeid(std::vector<std::pair<T, T>>))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write_vec_pair(io, name, std::any_cast<std::vector<std::pair<T, T>>>(a));
      };
  }

  template <typename T>
  void register_write_function_for_vector_of_vector() {
    write_functions[std::type_index(typeid(std::vector<std::vector<T>>))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write_vec_vec(io, name, std::any_cast<std::vector<std::vector<T>>>(a));
      };
  }

  template <typename T>
  void register_write_function_for_dict() {
    write_functions[std::type_index(typeid(std::map<std::string, T>))] =
      [](adios2::IO& io, const std::string& name, std::any a) {
        write_dict(io, name, std::any_cast<std::map<std::string, T>>(a));
      };
  }

  void write_any(adios2::IO& io, const std::string& name, const std::any& a) {
    auto it = write_functions.find(a.type());
    if (it != write_functions.end()) {
      it->second(io, name, a);
    } else {
      throw std::runtime_error("No write function registered for this type");
    }
  }

  void Parameters::write(adios2::IO& io) const {
    register_write_function<bool>();
    register_write_function<std::uint8_t>();
    register_write_function<float>();
    register_write_function<double>();
    register_write_function<long double>();
    register_write_function<int>();
    register_write_function<unsigned int>();
    register_write_function<long int>();
    register_write_function<unsigned long int>();
    register_write_function<long long int>();
    register_write_function<unsigned long long int>();
    register_write_function<short>();
    register_write_function<unsigned short>();
    register_write_function<Dimension>();
    register_write_function<std::string>();
    register_write_function<ntt::FldsBC>();
    register_write_function<ntt::PrtlBC>();
    register_write_function<ntt::Coord>();
    register_write_function<ntt::Metric>();
    register_write_function<ntt::SimEngine>();

    register_write_function_for_pair<std::uint8_t>();
    register_write_function_for_pair<float>();
    register_write_function_for_pair<double>();
    register_write_function_for_pair<long double>();
    register_write_function_for_pair<int>();
    register_write_function_for_pair<unsigned int>();
    register_write_function_for_pair<long int>();
    register_write_function_for_pair<unsigned long int>();
    register_write_function_for_pair<long long int>();
    register_write_function_for_pair<unsigned long long int>();
    register_write_function_for_pair<short>();
    register_write_function_for_pair<unsigned short>();
    register_write_function_for_pair<std::string>();
    register_write_function_for_pair<ntt::FldsBC>();
    register_write_function_for_pair<ntt::PrtlBC>();
    register_write_function_for_pair<ntt::Coord>();
    register_write_function_for_pair<ntt::Metric>();
    register_write_function_for_pair<ntt::SimEngine>();

    register_write_function_for_vector<std::uint8_t>();
    register_write_function_for_vector<float>();
    register_write_function_for_vector<double>();
    register_write_function_for_vector<long double>();
    register_write_function_for_vector<int>();
    register_write_function_for_vector<unsigned int>();
    register_write_function_for_vector<long int>();
    register_write_function_for_vector<unsigned long int>();
    register_write_function_for_vector<long long int>();
    register_write_function_for_vector<unsigned long long int>();
    register_write_function_for_vector<short>();
    register_write_function_for_vector<unsigned short>();
    register_write_function_for_vector<std::string>();
    register_write_function_for_vector<ntt::FldsBC>();
    register_write_function_for_vector<ntt::PrtlBC>();
    register_write_function_for_vector<ntt::Coord>();
    register_write_function_for_vector<ntt::Metric>();
    register_write_function_for_vector<ntt::SimEngine>();

    register_write_function_for_vector_of_pair<std::uint8_t>();
    register_write_function_for_vector_of_pair<float>();
    register_write_function_for_vector_of_pair<double>();
    register_write_function_for_vector_of_pair<long double>();
    register_write_function_for_vector_of_pair<int>();
    register_write_function_for_vector_of_pair<unsigned int>();
    register_write_function_for_vector_of_pair<long int>();
    register_write_function_for_vector_of_pair<unsigned long int>();
    register_write_function_for_vector_of_pair<long long int>();
    register_write_function_for_vector_of_pair<unsigned long long int>();
    register_write_function_for_vector_of_pair<short>();
    register_write_function_for_vector_of_pair<unsigned short>();
    register_write_function_for_vector_of_pair<std::string>();
    register_write_function_for_vector_of_pair<ntt::FldsBC>();
    register_write_function_for_vector_of_pair<ntt::PrtlBC>();
    register_write_function_for_vector_of_pair<ntt::Coord>();
    register_write_function_for_vector_of_pair<ntt::Metric>();
    register_write_function_for_vector_of_pair<ntt::SimEngine>();

    register_write_function_for_vector_of_vector<std::uint8_t>();
    register_write_function_for_vector_of_vector<float>();
    register_write_function_for_vector_of_vector<double>();
    register_write_function_for_vector_of_vector<long double>();
    register_write_function_for_vector_of_vector<int>();
    register_write_function_for_vector_of_vector<unsigned int>();
    register_write_function_for_vector_of_vector<long int>();
    register_write_function_for_vector_of_vector<unsigned long int>();
    register_write_function_for_vector_of_vector<long long int>();
    register_write_function_for_vector_of_vector<unsigned long long int>();
    register_write_function_for_vector_of_vector<short>();
    register_write_function_for_vector_of_vector<unsigned short>();
    register_write_function_for_vector_of_vector<std::string>();
    register_write_function_for_vector_of_vector<ntt::FldsBC>();
    register_write_function_for_vector_of_vector<ntt::PrtlBC>();
    register_write_function_for_vector_of_vector<ntt::Coord>();
    register_write_function_for_vector_of_vector<ntt::Metric>();
    register_write_function_for_vector_of_vector<ntt::SimEngine>();

    register_write_function_for_dict<std::uint8_t>();
    register_write_function_for_dict<float>();
    register_write_function_for_dict<double>();
    register_write_function_for_dict<long double>();
    register_write_function_for_dict<int>();
    register_write_function_for_dict<unsigned int>();
    register_write_function_for_dict<long int>();
    register_write_function_for_dict<unsigned long int>();
    register_write_function_for_dict<long long int>();
    register_write_function_for_dict<unsigned long long int>();
    register_write_function_for_dict<short>();
    register_write_function_for_dict<unsigned short>();
    register_write_function_for_dict<std::string>();

    for (auto& [key, value] : allVars()) {
      // @TODO: add particles.species support in attrs
      if (key == "particles.species") {
        continue;
      }
      try {
        write_any(io, key, value);
      } catch (const std::exception& e) {
        raise::Warning(
          fmt::format("Failed to write parameter '%s', skipping. Error msg: %s",
                      key.c_str(),
                      e.what()),
          HERE);
        continue;
      }
    }
  }

} // namespace prm

#endif // OUTPUT_ENABLED
